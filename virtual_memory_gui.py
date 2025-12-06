import sys
import math
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from collections import deque, OrderedDict, defaultdict
from typing import List, Dict, Tuple, Optional
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import os


class Page:
    def __init__(self, pid: int, page_index: int, global_page_id: int):
        self.pid = pid
        self.page_index = page_index
        self.global_id = global_page_id
        self.valid = False
        self.last_access_time = 0
        self.reference_bit = 0

    def __repr__(self):
        return f"Page(pid={self.pid},p={self.page_index},gid={self.global_id},v={self.valid})"

class Process:
    def __init__(self, pid: int, size: int, page_size: int, start_global_page: int):
        self.pid = pid
        self.size = size
        self.page_size = page_size
        self.num_pages = max(1, math.ceil(size / page_size))
        self.start_global_page = start_global_page
        self.pages: List[Page] = [Page(pid, i, start_global_page + i) for i in range(self.num_pages)]

    def page_of_loc(self, loc: int) -> int:
        if loc < 0 or loc >= self.size:
            raise ValueError(f"Access {loc} out of bounds for pid {self.pid} (size {self.size})")
        return loc // self.page_size

    def internal_fragmentation_bytes(self) -> int:
        rem = self.size % self.page_size
        return (self.page_size - rem) % self.page_size

class PhysicalMemory:
    def __init__(self, num_frames: int):
        self.num_frames = num_frames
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

class VMSimulator:
    def __init__(self, processes: Dict[int, Process], trace: List[Tuple[int,int]],
                 page_size: int, algorithm: str, prepage: bool, num_frames: int):
        self.processes = processes
        self.trace = trace
        self.page_size = page_size
        self.algorithm = algorithm.upper()
        self.prepage = prepage
        self.mem = PhysicalMemory(num_frames)

        self.time = 0
        self.page_faults = 0
        self.accesses = 0
        self.hits = 0

        # data for plotting over time
        self.faults_history = []      # cumulative faults at each access index
        self.frames_used_history = [] # frames used at each access

        # replacement structures
        self.fifo_queue = deque()
        self.lru_order = OrderedDict()
        self.clock_hand = 0

        # OPT precompute
        self.future_uses = None
        if self.algorithm == "OPT":
            self.future_uses = self._build_future_uses()

    def _build_future_uses(self):
        gpages = []
        for pid, loc in self.trace:
            proc = self.processes[pid]
            pidx = proc.page_of_loc(loc)
            gpages.append(proc.pages[pidx].global_id)

        future = [defaultdict(lambda: None) for _ in range(len(gpages))]
        last_pos = {}
        for i in range(len(gpages)-1, -1, -1):
            gid = gpages[i]
            for k, v in last_pos.items():
                future[i][k] = v
            last_pos[gid] = i
        return future

    def _ensure_page_in_memory(self, proc: Process, page_index: int, prepage_follow: Optional[int]=None):
        page = proc.pages[page_index]
        frame_idx = self.mem.find_frame_of(page)
        if frame_idx is not None:
            # hit
            page.valid = True
            page.last_access_time = self.time
            page.reference_bit = 1
            if self.algorithm == "LRU":
                gid = page.global_id
                if gid in self.lru_order:
                    self.lru_order.pop(gid)
                self.lru_order[gid] = frame_idx
            return frame_idx, False

        # fault
        self.page_faults += 1

        if not self.mem.is_full():
            for i in range(self.mem.num_frames):
                if self.mem.frames[i] is None:
                    slot = i
                    break
        else:
            slot = self._choose_victim_slot(prepage_follow)

        evicted = self.mem.frames[slot]
        if evicted is not None:
            evicted.valid = False
            evicted.reference_bit = 0
            if self.algorithm == "LRU":
                if evicted.global_id in self.lru_order:
                    self.lru_order.pop(evicted.global_id)
            if self.algorithm == "FIFO":
                try:
                    self.fifo_queue.remove(evicted.global_id)
                except ValueError:
                    pass

        self.mem.frames[slot] = page
        page.valid = True
        page.last_access_time = self.time
        page.reference_bit = 1

        if self.algorithm == "FIFO":
            self.fifo_queue.append(page.global_id)
        if self.algorithm == "LRU":
            gid = page.global_id
            if gid in self.lru_order:
                self.lru_order.pop(gid)
            self.lru_order[gid] = slot

        return slot, True

    def _choose_victim_slot(self, prepage_follow: Optional[int]=None) -> int:
        if self.algorithm == "FIFO":
            while self.fifo_queue:
                gid = self.fifo_queue[0]
                for idx, p in enumerate(self.mem.frames):
                    if p is not None and p.global_id == gid:
                        self.fifo_queue.popleft()
                        return idx
                self.fifo_queue.popleft()
            return 0

        if self.algorithm == "LRU":
            if self.lru_order:
                gid, slot = next(iter(self.lru_order.items()))
                self.lru_order.pop(gid)
                return slot
            return 0

        if self.algorithm == "CLOCK":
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
                    page.reference_bit = 0
                    self.clock_hand = (self.clock_hand + 1) % n
                if self.clock_hand == start:
                    victim = self.clock_hand
                    self.clock_hand = (self.clock_hand + 1) % n
                    return victim

        if self.algorithm == "OPT":
            if self.future_uses is None or not hasattr(self, "future_index"):
                return 0
            current_future = self.future_uses[self.future_index]
            worst_idx = None
            worst_next = -1
            for idx, p in enumerate(self.mem.frames):
                if p is None:
                    return idx
                gid = p.global_id
                nxt = current_future.get(gid, None)
                if nxt is None:
                    return idx
                if nxt > worst_next:
                    worst_next = nxt
                    worst_idx = idx
            return worst_idx if worst_idx is not None else 0

        return 0

    def run(self):
        # reset stats
        self.time = 0
        self.page_faults = 0
        self.accesses = 0
        self.hits = 0
        self.faults_history = []
        self.frames_used_history = []
        # reset memory and structures
        self.mem.frames = [None] * self.mem.num_frames
        self.fifo_queue.clear()
        self.lru_order.clear()
        self.clock_hand = 0
        if self.algorithm == "OPT":
            self.future_uses = self._build_future_uses()

        for i, (pid, loc) in enumerate(self.trace):
            self.future_index = i
            self.accesses += 1
            self.time += 1
            proc = self.processes.get(pid)
            if proc is None:
                # skip unknown
                self.faults_history.append(self.page_faults)
                self.frames_used_history.append(self.mem.occupied_frames())
                continue
            try:
                pidx = proc.page_of_loc(loc)
            except ValueError:
                self.faults_history.append(self.page_faults)
                self.frames_used_history.append(self.mem.occupied_frames())
                continue

            page = proc.pages[pidx]
            in_mem_idx = self.mem.find_frame_of(page)
            if in_mem_idx is not None:
                self.hits += 1
                page.last_access_time = self.time
                page.reference_bit = 1
                if self.algorithm == "LRU":
                    gid = page.global_id
                    if gid in self.lru_order:
                        self.lru_order.pop(gid)
                    self.lru_order[gid] = in_mem_idx
            else:
                slot, did_fault = self._ensure_page_in_memory(proc, pidx)
                # pre-paging
                if self.prepage:
                    next_pidx = (pidx + 1) % proc.num_pages
                    if next_pidx != pidx:
                        if self.mem.find_frame_of(proc.pages[next_pidx]) is None:
                            self._ensure_page_in_memory(proc, next_pidx, prepage_follow=proc.pages[pidx].global_id)

            self.faults_history.append(self.page_faults)
            self.frames_used_history.append(self.mem.occupied_frames())

    def summary_text(self) -> str:
        fault_rate = (self.page_faults / self.accesses) if self.accesses > 0 else 0.0
        hit_rate = (self.hits / self.accesses) if self.accesses > 0 else 0.0
        out = []
        out.append("=== Simulation Summary ===")
        out.append(f"Algorithm: {self.algorithm}    Pre-paging: {self.prepage}")
        out.append(f"Page size: {self.page_size} bytes")
        out.append(f"Frames: {self.mem.num_frames}    Accesses: {self.accesses}")
        out.append(f"Page faults: {self.page_faults}")
        out.append(f"Hits: {self.hits}")
        out.append(f"Fault rate: {fault_rate:.4f}    Hit rate: {hit_rate:.4f}")
        out.append(f"Memory occupancy (frames used): {self.mem.occupied_frames()} / {self.mem.num_frames}")
        total_internal_frag = sum(proc.internal_fragmentation_bytes() for proc in self.processes.values())
        out.append(f"Estimated internal fragmentation (sum per-process): {total_internal_frag} bytes")
        for pid, proc in self.processes.items():
            out.append(f"  PID {pid}: pages={proc.num_pages}, internal_frag={proc.internal_fragmentation_bytes()} bytes")
        out.append("===========================")
        return "\n".join(out)

# ------------------ Input readers ------------------ #

def read_plist(path: str, page_size: int) -> Dict[int, Process]:
    processes = {}
    global_page_base = 0
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, "r") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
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
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, "r") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) < 2:
                continue
            pid = int(parts[0])
            loc = int(parts[1])
            trace.append((pid, loc))
    return trace

# ------------------ GUI ------------------ #

class VMSimGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Virtual Memory Simulator (GUI)")
        self.geometry("1000x700")

        # Top frame - inputs
        top = ttk.Frame(self)
        top.pack(side=tk.TOP, fill=tk.X, padx=8, pady=6)

        # plist selector
        ttk.Label(top, text="plist (pid size) file:").grid(row=0, column=0, sticky=tk.W)
        self.plist_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.plist_var, width=40).grid(row=0, column=1, sticky=tk.W)
        ttk.Button(top, text="Browse", command=self.browse_plist).grid(row=0, column=2, padx=6)

        # ptrace selector
        ttk.Label(top, text="ptrace (pid loc) file:").grid(row=1, column=0, sticky=tk.W)
        self.ptrace_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.ptrace_var, width=40).grid(row=1, column=1, sticky=tk.W)
        ttk.Button(top, text="Browse", command=self.browse_ptrace).grid(row=1, column=2, padx=6)

        # page size
        ttk.Label(top, text="Page size (bytes):").grid(row=0, column=3, sticky=tk.W, padx=(20,0))
        self.page_size_var = tk.StringVar(value="4096")
        ttk.Entry(top, textvariable=self.page_size_var, width=10).grid(row=0, column=4, sticky=tk.W)

        # algorithm
        ttk.Label(top, text="Algorithm:").grid(row=1, column=3, sticky=tk.W, padx=(20,0))
        self.alg_var = tk.StringVar(value="LRU")
        ttk.Combobox(top, values=["FIFO","LRU","CLOCK","OPT"], textvariable=self.alg_var, width=10, state="readonly").grid(row=1, column=4, sticky=tk.W)

        # prepage
        ttk.Label(top, text="Pre-paging:").grid(row=0, column=5, sticky=tk.W, padx=(20,0))
        self.prepage_var = tk.StringVar(value="-")
        ttk.Combobox(top, values=["+","-"], textvariable=self.prepage_var, width=5, state="readonly").grid(row=0, column=6, sticky=tk.W)

        # num frames
        ttk.Label(top, text="Number of frames:").grid(row=1, column=5, sticky=tk.W, padx=(20,0))
        self.frames_var = tk.StringVar(value="64")
        ttk.Entry(top, textvariable=self.frames_var, width=8).grid(row=1, column=6, sticky=tk.W)

        # run & save buttons
        ttk.Button(top, text="Run Simulation", command=self.run_simulation).grid(row=0, column=7, rowspan=2, padx=8)
        ttk.Button(top, text="Save Log", command=self.save_log).grid(row=0, column=8, rowspan=2, padx=2)

        # Middle: left textarea summary, right matplotlib plot
        mid = ttk.Frame(self)
        mid.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=6)

        # summary text area
        left = ttk.Frame(mid)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        ttk.Label(left, text="Simulation Log / Summary").pack(anchor=tk.W)
        self.log_area = scrolledtext.ScrolledText(left, width=50, height=30)
        self.log_area.pack(fill=tk.BOTH, expand=True)

        # plotting area
        right = ttk.Frame(mid)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        ttk.Label(right, text="Plots").pack(anchor=tk.W)
        self.fig = Figure(figsize=(6,4), dpi=100)
        self.ax1 = self.fig.add_subplot(211)
        self.ax2 = self.fig.add_subplot(212, sharex=self.ax1)
        self.fig.tight_layout()

        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # store last simulation text
        self.last_sim_text = ""

    def browse_plist(self):
        p = filedialog.askopenfilename(title="Select plist file (format: pid size per line)", filetypes=[("Text files","*.txt;*.plist;*.*")])
        if p:
            self.plist_var.set(p)

    def browse_ptrace(self):
        p = filedialog.askopenfilename(title="Select ptrace file (format: pid loc per line)", filetypes=[("Text files","*.txt;*.*")])
        if p:
            self.ptrace_var.set(p)

    def run_simulation(self):
        plist_path = self.plist_var.get().strip()
        ptrace_path = self.ptrace_var.get().strip()
        if not plist_path or not ptrace_path:
            messagebox.showerror("Missing files", "Please specify both plist and ptrace files.")
            return
        try:
            page_size = int(self.page_size_var.get())
            num_frames = int(self.frames_var.get())
        except ValueError:
            messagebox.showerror("Invalid number", "Page size and number of frames must be integers.")
            return
        algorithm = self.alg_var.get()
        prepage = True if self.prepage_var.get() == "+" else False

        try:
            processes = read_plist(plist_path, page_size)
            trace = read_ptrace(ptrace_path)
        except Exception as e:
            messagebox.showerror("File error", str(e))
            return

        sim = VMSimulator(processes, trace, page_size, algorithm, prepage, num_frames)
        self.log_area.delete("1.0", tk.END)
        self.log_area.insert(tk.END, f"Starting simulation: alg={algorithm}, prepage={prepage}, frames={num_frames}, page_size={page_size}\n")
        self.update_idletasks()
        sim.run()
        text = sim.summary_text()
        self.last_sim_text = text
        self.log_area.insert(tk.END, text + "\n\n")
        self.log_area.insert(tk.END, f"Total accesses: {sim.accesses}\n")
        self.log_area.insert(tk.END, f"Faults history length: {len(sim.faults_history)}\n")
        # plot
        self.plot_results(sim)
        messagebox.showinfo("Simulation finished", f"Simulation finished. Page faults: {sim.page_faults}")

    def plot_results(self, sim: VMSimulator):
        self.ax1.clear()
        self.ax2.clear()
        if sim.faults_history:
            # cumulative faults vs access index
            accesses = list(range(1, len(sim.faults_history)+1))
            self.ax1.plot(accesses, sim.faults_history, label="Cumulative Page Faults")
            self.ax1.set_ylabel("Cumulative Faults")
            self.ax1.legend()
        if sim.frames_used_history:
            accesses = list(range(1, len(sim.frames_used_history)+1))
            self.ax2.plot(accesses, sim.frames_used_history, label="Frames Used")
            self.ax2.set_ylabel("Frames Used")
            self.ax2.set_xlabel("Access #")
            self.ax2.legend()
        self.fig.tight_layout()
        self.canvas.draw()

    def save_log(self):
        if not self.last_sim_text:
            messagebox.showwarning("No log", "No simulation log to save. Run a simulation first.")
            return
        p = filedialog.asksaveasfilename(title="Save simulation log", defaultextension=".txt", filetypes=[("Text files","*.txt"),("All","*.*")])
        if not p:
            return
        try:
            with open(p, "w") as f:
                f.write(self.last_sim_text)
            messagebox.showinfo("Saved", f"Simulation summary saved to {p}")
        except Exception as e:
            messagebox.showerror("Save error", str(e))

# ------------------ Run GUI ------------------ #

def main():
    app = VMSimGUI()
    app.mainloop()

if __name__ == "__main__":
    main()
