#!/usr/bin/env python3
"""
Virtual Memory Simulator (Python)

Features:
- Paging simulation with configurable page size and number of frames
- Replacement algorithms: FIFO, LRU, CLOCK, OPT (optimal)
- Optional pre-paging (bring next page upon a page fault)
- Fragmentation stats (internal fragmentation)
- Input formats:
    plist: lines of "<pid> <size>"
    ptrace: lines of "<pid> <loc>"  (each access per line)
"""

import sys
import math
from collections import deque, defaultdict, OrderedDict
from typing import List, Dict, Tuple, Optional

# ---------- Data structures ----------

class Page:
    def __init__(self, pid: int, page_index: int, global_page_id: int):
        self.pid = pid
        self.page_index = page_index  # page number within process
        self.global_id = global_page_id  # unique id to identify page
        self.valid = False
        self.last_access_time = 0  # for LRU or statistics
        self.reference_bit = 0     # for CLOCK (0/1)

    def __repr__(self):
        return f"Page(pid={self.pid},p={self.page_index},gid={self.global_id},v={self.valid})"


class Process:
    def __init__(self, pid: int, size: int, page_size: int, start_global_page: int):
        self.pid = pid
        self.size = size  # total addressable locations (bytes)
        self.page_size = page_size
        self.num_pages = max(1, math.ceil(size / page_size))
        self.start_global_page = start_global_page  # base offset to create unique global ids
        # create page objects
        self.pages: List[Page] = [
            Page(pid, i, start_global_page + i) for i in range(self.num_pages)
        ]

    def page_of_loc(self, loc: int) -> int:
        if loc < 0 or loc >= self.size:
            raise ValueError(f"Access {loc} out of bounds for pid {self.pid} (size {self.size})")
        return loc // self.page_size

    def internal_fragmentation_bytes(self) -> int:
        # internal fragmentation = (page_size - (size % page_size)) % page_size
        rem = self.size % self.page_size
        return (self.page_size - rem) % self.page_size

    def __repr__(self):
        return f"Process(pid={self.pid},size={self.size},pages={self.num_pages})"


class PhysicalMemory:
    def __init__(self, num_frames: int):
        self.num_frames = num_frames
        # frames will hold Page or None
        self.frames: List[Optional[Page]] = [None] * num_frames

    def occupied_frames(self) -> int:
        return sum(1 for p in self.frames if p is not None)

    def is_full(self) -> bool:
        return self.occupied_frames() >= self.num_frames

    def find_frame_of(self, page: Page) -> Optional[int]:
        for i, p in enumerate(self.frames):
            if p is not None and p.global_id == page.global_id:
                return i
        return None


# ---------- Simulator ----------

class VMSimulator:
    def __init__(
        self,
        processes: Dict[int, Process],
        trace: List[Tuple[int,int]],
        page_size: int,
        algorithm: str,
        prepage: bool,
        num_frames: int
    ):
        self.processes = processes
        self.trace = trace  # list of (pid, loc)
        self.page_size = page_size
        self.algorithm = algorithm.upper()
        self.prepage = prepage
        self.mem = PhysicalMemory(num_frames)

        # bookkeeping
        self.time = 0
        self.page_faults = 0
        self.accesses = 0
        self.hits = 0

        # replacement structures
        # FIFO: queue of frame indices in order inserted
        self.fifo_queue = deque()
        # LRU: OrderedDict mapping global_page_id -> frame_index, most recent at end
        self.lru_order = OrderedDict()
        # CLOCK: pointer index
        self.clock_hand = 0
        # For OPT: we precompute future uses for each access (list of times)
        self.future_uses = None
        if self.algorithm == "OPT":
            self.future_uses = self._build_future_uses()

    # Precompute: for each index in trace, map global_page_id -> next use index (fast)
    def _build_future_uses(self):
        future = [defaultdict(lambda: None) for _ in range(len(self.trace))]
        # build list of global_page_ids for each access
        gpages = []
        for pid, loc in self.trace:
            proc = self.processes[pid]
            pidx = proc.page_of_loc(loc)
            gpages.append(proc.pages[pidx].global_id)

        # Track next occurrence positions using last_pos dict
        last_pos = {}
        # traverse from end to start
        for i in range(len(gpages)-1, -1, -1):
            gid = gpages[i]
            # copy last_pos into future[i]
            for k, v in last_pos.items():
                future[i][k] = v
            # record this occurrence as next for previous positions
            last_pos[gid] = i
        return future

    def _get_global_id(self, pid: int, loc: int) -> int:
        proc = self.processes[pid]
        pidx = proc.page_of_loc(loc)
        return proc.pages[pidx].global_id

    def _ensure_page_in_memory(self, proc: Process, page_index: int, prepage_follow: Optional[int]=None):
        """
        Ensure page (proc.pages[page_index]) is loaded in memory.
        If not loaded => page fault and replacement per algorithm.
        Return frame index where loaded.
        """
        page = proc.pages[page_index]
        frame_idx = self.mem.find_frame_of(page)
        if frame_idx is not None:
            # page already present: update metadata
            page.valid = True
            page.last_access_time = self.time
            page.reference_bit = 1
            # update LRU structure if used
            if self.algorithm == "LRU":
                # move to end (most recent)
                gid = page.global_id
                if gid in self.lru_order:
                    self.lru_order.pop(gid)
                self.lru_order[gid] = frame_idx
            return frame_idx, False  # no fault

        # Page fault
        self.page_faults += 1

        # if there's a free frame, use it
        if not self.mem.is_full():
            for i in range(self.mem.num_frames):
                if self.mem.frames[i] is None:
                    slot = i
                    break
        else:
            # Replacement required
            slot = self._choose_victim_slot(prepage_follow)

        # evict occupant if any
        evicted = self.mem.frames[slot]
        if evicted is not None:
            evicted.valid = False
            evicted.reference_bit = 0
            # remove from LRU/FIFO if present
            if self.algorithm == "LRU":
                if evicted.global_id in self.lru_order:
                    self.lru_order.pop(evicted.global_id)
            if self.algorithm == "FIFO":
                # If FIFO queue contains slot's page id, remove it. We track pages in queue, not slots.
                try:
                    self.fifo_queue.remove(evicted.global_id)
                except ValueError:
                    pass

        # place the new page into slot
        self.mem.frames[slot] = page
        page.valid = True
        page.last_access_time = self.time
        page.reference_bit = 1

        # update replacement data structures
        if self.algorithm == "FIFO":
            self.fifo_queue.append(page.global_id)
        if self.algorithm == "LRU":
            gid = page.global_id
            if gid in self.lru_order:
                self.lru_order.pop(gid)
            self.lru_order[gid] = slot
        if self.algorithm == "CLOCK":
            # nothing needed beyond setting reference_bit; clock_hand maintained in choose
            pass

        return slot, True  # loaded into slot, fault occurred

    def _choose_victim_slot(self, prepage_follow: Optional[int]=None) -> int:
        """Return index of frame to evict according to replacement algorithm.
        prepage_follow: for OPT may supply a specific gid to consider as the page we just loaded;*/
        """
        if self.algorithm in ("FIFO",):
            # victim is the page that has been in memory the longest (queue head)
            # But we store global ids in fifo_queue; map to frame index
            # Pop front until its page still exists in memory and matches a frame
            while self.fifo_queue:
                gid = self.fifo_queue[0]
                # find frame for gid
                for idx, p in enumerate(self.mem.frames):
                    if p is not None and p.global_id == gid:
                        # found victim frame index
                        self.fifo_queue.popleft()
                        return idx
                # otherwise this gid is stale; pop and continue
                self.fifo_queue.popleft()
            # fallback (shouldn't happen): pick frame 0
            return 0

        elif self.algorithm in ("LRU",):
            # victim = least recently used -> first item in OrderedDict
            if self.lru_order:
                gid, slot = next(iter(self.lru_order.items()))
                # remove it
                self.lru_order.pop(gid)
                return slot
            # fallback
            return 0

        elif self.algorithm == "CLOCK":
            n = self.mem.num_frames
            start = self.clock_hand
            while True:
                page = self.mem.frames[self.clock_hand]
                if page is None:
                    victim = self.clock_hand
                    self.clock_hand = (self.clock_hand + 1) % n
                    return victim
                if page.reference_bit == 0:
                    victim = self.clock_hand
                    self.clock_hand = (self.clock_hand + 1) % n
                    return victim
                else:
                    # give second chance
                    page.reference_bit = 0
                    self.clock_hand = (self.clock_hand + 1) % n
                if self.clock_hand == start:
                    # looped all the way; pick current
                    victim = self.clock_hand
                    self.clock_hand = (self.clock_hand + 1) % n
                    return victim

        elif self.algorithm == "OPT":
            # Optimal: choose page whose next use is farthest in future (or never)
            # We need current trace index to inspect future uses. We'll rely on self.future_index
            if self.future_uses is None or not hasattr(self, "future_index"):
                # No info; fallback to FIFO slot 0
                return 0
            current_future = self.future_uses[self.future_index]
            # For each frame, find next use (None = never used again -> ideal victim)
            worst_idx = None
            worst_next = -1
            for idx, p in enumerate(self.mem.frames):
                if p is None:
                    # empty frame, can use directly
                    return idx
                gid = p.global_id
                nxt = current_future.get(gid, None)
                if nxt is None:
                    # never used again -> best victim
                    return idx
                # choose page with largest nxt index
                if nxt > worst_next:
                    worst_next = nxt
                    worst_idx = idx
            return worst_idx if worst_idx is not None else 0

        else:
            # default fallback
            return 0

    def run(self):
        # For OPT we already built future_uses; set future_index as we progress
        for i, (pid, loc) in enumerate(self.trace):
            self.future_index = i  # used by OPT victim selection
            self.accesses += 1
            self.time += 1
            proc = self.processes.get(pid)
            if proc is None:
                print(f"[Warning] access to unknown pid {pid} ignored")
                continue
            try:
                pidx = proc.page_of_loc(loc)
            except ValueError as e:
                print(f"[Warning] {e} -- skipping access")
                continue

            # check if page in memory
            page = proc.pages[pidx]
            in_mem_idx = self.mem.find_frame_of(page)
            if in_mem_idx is not None:
                # hit
                self.hits += 1
                page.last_access_time = self.time
                page.reference_bit = 1
                if self.algorithm == "LRU":
                    # update LRU order
                    gid = page.global_id
                    if gid in self.lru_order:
                        self.lru_order.pop(gid)
                    self.lru_order[gid] = in_mem_idx
            else:
                # page fault: load the requested page (may evict)
                slot, did_fault = self._ensure_page_in_memory(proc, pidx)
                # optional pre-paging: bring the next page (circular within process) if requested
                if self.prepage:
                    # choose next page index in logical address space
                    next_pidx = (pidx + 1) % proc.num_pages
                    # avoid pre-paging the same page if already loaded or the same page
                    if next_pidx != pidx:
                        # attempt to bring next page if not present
                        if self.mem.find_frame_of(proc.pages[next_pidx]) is None:
                            # Prepage with knowledge of recently loaded page (no special param needed)
                            self._ensure_page_in_memory(proc, next_pidx, prepage_follow=proc.pages[pidx].global_id)

        # finished trace

    def summary(self):
        fault_rate = (self.page_faults / self.accesses) if self.accesses > 0 else 0.0
        hit_rate = (self.hits / self.accesses) if self.accesses > 0 else 0.0
        print("=== Simulation Summary ===")
        print(f"Algorithm: {self.algorithm}    Pre-paging: {self.prepage}")
        print(f"Page size: {self.page_size} bytes")
        print(f"Frames: {self.mem.num_frames}    Accesses: {self.accesses}")
        print(f"Page faults: {self.page_faults}")
        print(f"Hits: {self.hits}")
        print(f"Fault rate: {fault_rate:.4f}    Hit rate: {hit_rate:.4f}")
        print(f"Memory occupancy (frames used): {self.mem.occupied_frames()} / {self.mem.num_frames}")
        # fragmentation
        total_internal_frag = sum(proc.internal_fragmentation_bytes() for proc in self.processes.values())
        print(f"Estimated internal fragmentation (sum per-process): {total_internal_frag} bytes")
        for pid, proc in self.processes.items():
            print(f"  PID {pid}: pages={proc.num_pages}, internal_frag={proc.internal_fragmentation_bytes()} bytes")
        print("===========================")


# ---------- Input parsing ----------

def read_plist(path: str, page_size: int) -> Dict[int, Process]:
    processes = {}
    global_page_base = 0
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            pid = int(parts[0])
            size = int(parts[1])
            proc = Process(pid, size, page_size, global_page_base)
            processes[pid] = proc
            global_page_base += proc.num_pages
    return processes

def read_ptrace(path: str) -> List[Tuple[int,int]]:
    trace = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            parts = line.split()
            if len(parts) < 2: continue
            pid = int(parts[0])
            loc = int(parts[1])
            trace.append((pid, loc))
    return trace

# ---------- Main entry ----------

def print_usage_and_exit():
    print("Usage: python3 vmsim.py plist.txt ptrace.txt <page_size> <algorithm> <prepage_flag> <num_frames>")
    print("  algorithm: FIFO | LRU | CLOCK | OPT")
    print("  prepage_flag: + (enable) | - (disable)")
    sys.exit(1)

def main(argv):
    if len(argv) != 7:
        print_usage_and_exit()

    _, plist_path, ptrace_path, page_size_s, alg, prepage_flag, num_frames_s = argv
    try:
        page_size = int(page_size_s)
        num_frames = int(num_frames_s)
    except ValueError:
        print("page_size and num_frames must be integers")
        sys.exit(1)

    prepage = True if prepage_flag == "+" else False

    alg_u = alg.upper()
    if alg_u not in ("FIFO", "LRU", "CLOCK", "OPT"):
        print("Unsupported algorithm:", alg)
        print_usage_and_exit()

    processes = read_plist(plist_path, page_size)
    if not processes:
        print("No processes read from plist")
        sys.exit(1)
    trace = read_ptrace(ptrace_path)
    if not trace:
        print("Warning: empty trace")

    sim = VMSimulator(processes, trace, page_size, alg_u, prepage, num_frames)
    sim.run()
    sim.summary()

if __name__ == "__main__":
    main(sys.argv)
