"""Interactive local showcase for the supplied inventory-control environment.

This program visualizes a real episode of ``MultiAgentInvManagementDiv``.  It
does not load a trained GNN/MARL checkpoint or claim experimental results.  Its
two policies are transparent (s, S) inventory-control heuristics so a presenter
can explain the environment, demand shock and evaluation metrics in real time.
"""

from __future__ import annotations

import os
import tkinter as tk
from dataclasses import dataclass
from tkinter import ttk

os.environ.setdefault("RAY_AUTH_MODE", "disabled")

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from env3rundiv import MultiAgentInvManagementDiv


CONNECTIONS = {
    0: [1, 2],
    1: [3, 4],
    2: [4, 5],
    3: [],
    4: [],
    5: [],
}
NODE_POSITIONS = {
    0: (0.50, 0.87),
    1: (0.27, 0.60),
    2: (0.73, 0.60),
    3: (0.10, 0.25),
    4: (0.50, 0.25),
    5: (0.90, 0.25),
}
NODE_LABELS = {
    0: "Supplier 0",
    1: "DC 1",
    2: "DC 2",
    3: "Retailer 3",
    4: "Retailer 4",
    5: "Retailer 5",
}

NAVY = "#102A43"
BLUE = "#1D4ED8"
TEAL = "#0F766E"
AMBER = "#D97706"
RED = "#B91C1C"
INK = "#243B53"
MUTED = "#627D98"
CANVAS = "#F7F9FC"
WHITE = "#FFFFFF"
BACKLOG_WARNING_THRESHOLD = 1
BACKLOG_CRITICAL_THRESHOLD = 20


@dataclass
class PeriodRecord:
    period: int
    profit: float
    inventory: float
    backlog: float
    rewards: float
    node_info: dict


class ISHSCMSApp(tk.Tk):
    """A small, presentation-friendly ISH-SCM dashboard."""

    def __init__(self) -> None:
        super().__init__()
        self.title("SCM | Ishaan Sharma & Smit Ela")
        self.geometry("1460x900")
        self.minsize(1180, 720)
        self.configure(bg=CANVAS)

        self.periods_var = tk.IntVar(value=18)
        self.scenario_var = tk.StringVar(value="Demand shock")
        self.policy_var = tk.StringVar(value="Responsive (s, S)")
        self.current_period = tk.IntVar(value=0)
        self.records: list[PeriodRecord] = []
        self.env: MultiAgentInvManagementDiv | None = None
        self._configure_style()
        self._build_layout()
        self.run_scenario()

    def _configure_style(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TFrame", background=CANVAS)
        style.configure("Card.TFrame", background=WHITE)
        style.configure("Title.TLabel", background=NAVY, foreground=WHITE, font=("Segoe UI", 23, "bold"))
        style.configure("Subtitle.TLabel", background=NAVY, foreground="#D9E2EC", font=("Segoe UI", 10))
        style.configure("Section.TLabel", background=CANVAS, foreground=NAVY, font=("Segoe UI", 11, "bold"))
        style.configure("CardTitle.TLabel", background=WHITE, foreground=MUTED, font=("Segoe UI", 9, "bold"))
        style.configure("Metric.TLabel", background=WHITE, foreground=NAVY, font=("Segoe UI", 20, "bold"))
        style.configure("Status.TLabel", background=CANVAS, foreground=MUTED, font=("Segoe UI", 9))
        style.configure("TButton", font=("Segoe UI", 10, "bold"), padding=(10, 6))
        style.configure("Primary.TButton", background=BLUE, foreground=WHITE)
        style.map("Primary.TButton", background=[("active", "#1E40AF")])
        style.configure("Treeview", background=WHITE, fieldbackground=WHITE, foreground=INK, rowheight=25, font=("Segoe UI", 9))
        style.configure("Treeview.Heading", background="#EAF2FF", foreground=NAVY, font=("Segoe UI", 9, "bold"))

    def _build_layout(self) -> None:
        header = ttk.Frame(self, style="TFrame")
        header.configure(height=96)
        header.pack(fill="x")
        banner = tk.Frame(header, bg=NAVY, height=96)
        banner.pack(fill="both", expand=True)
        tk.Label(banner, text="SCM", bg=NAVY, fg=WHITE, font=("Segoe UI", 25, "bold")).pack(anchor="w", padx=28, pady=(15, 0))
        tk.Label(
            banner,
            text="Supply Chain Monitoring and Simulation Workspace | Ishaan Sharma & Smit Ela",
            bg=NAVY,
            fg="#D9E2EC",
            font=("Segoe UI", 10),
        ).pack(anchor="w", padx=29, pady=(3, 0))
        tk.Label(
            banner,
            text="Local simulation workspace | deterministic scenarios | policy comparison",
            bg=NAVY,
            fg="#9FB3C8",
            font=("Segoe UI", 9),
        ).pack(anchor="e", padx=28, pady=(0, 13))

        body = ttk.Frame(self, padding=(20, 16, 20, 10))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=0)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        controls = ttk.Frame(body, style="Card.TFrame", padding=16, width=250)
        controls.grid(row=0, column=0, sticky="nsw", padx=(0, 16))
        controls.grid_propagate(False)
        ttk.Label(controls, text="SCM controls", style="Section.TLabel").pack(anchor="w", pady=(0, 14))
        ttk.Label(controls, text="Demand profile", style="CardTitle.TLabel").pack(anchor="w")
        scenario = ttk.Combobox(controls, textvariable=self.scenario_var, state="readonly", values=["Stable demand", "Demand shock"], width=22)
        scenario.pack(fill="x", pady=(5, 14))
        ttk.Label(controls, text="Replenishment policy", style="CardTitle.TLabel").pack(anchor="w")
        policy = ttk.Combobox(controls, textvariable=self.policy_var, state="readonly", values=["Responsive (s, S)", "Conservative (s, S)", "No replenishment"], width=22)
        policy.pack(fill="x", pady=(5, 14))
        ttk.Label(controls, text="Simulation periods", style="CardTitle.TLabel").pack(anchor="w")
        periods = ttk.Spinbox(controls, from_=8, to=30, textvariable=self.periods_var, width=10, justify="center")
        periods.pack(anchor="w", pady=(5, 14))
        ttk.Button(controls, text="Run scenario", style="Primary.TButton", command=self.run_scenario).pack(fill="x", pady=(2, 10))
        ttk.Button(controls, text="Reset timeline", command=self.reset_timeline).pack(fill="x")

        ttk.Separator(controls).pack(fill="x", pady=18)
        ttk.Label(controls, text="How to explain this", style="Section.TLabel").pack(anchor="w", pady=(0, 7))
        explanation = (
            "Each node observes inventory, backlog, pipeline orders and recent signals. "
            "The policy selects reorder point s and order-up-to level S. "
            "The dashboard then advances the real simulator one period at a time."
        )
        tk.Label(controls, text=explanation, wraplength=212, justify="left", bg=WHITE, fg=INK, font=("Segoe UI", 9), padx=0, pady=0).pack(anchor="w")

        content = ttk.Frame(body)
        content.grid(row=0, column=1, sticky="nsew")
        content.columnconfigure(0, weight=1)
        content.rowconfigure(2, weight=1)
        self._build_metrics(content)
        self._build_timeline(content)
        self._build_charts(content)

    def _build_metrics(self, parent: ttk.Frame) -> None:
        metrics = ttk.Frame(parent)
        metrics.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        for column in range(4):
            metrics.columnconfigure(column, weight=1)
        self.metric_values: dict[str, ttk.Label] = {}
        cards = [("Period", "0 / 0"), ("Period profit", "0.0"), ("Total inventory", "0"), ("Total backlog", "0")]
        for column, (name, value) in enumerate(cards):
            card = ttk.Frame(metrics, style="Card.TFrame", padding=(15, 10))
            card.grid(row=0, column=column, sticky="ew", padx=(0 if column == 0 else 8, 0))
            ttk.Label(card, text=name.upper(), style="CardTitle.TLabel").pack(anchor="w")
            label = ttk.Label(card, text=value, style="Metric.TLabel")
            label.pack(anchor="w", pady=(2, 0))
            self.metric_values[name] = label

    def _build_timeline(self, parent: ttk.Frame) -> None:
        timeline = ttk.Frame(parent, style="Card.TFrame", padding=(14, 10))
        timeline.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        timeline.columnconfigure(1, weight=1)
        ttk.Button(timeline, text="<", width=3, command=self.previous_period).grid(row=0, column=0, padx=(0, 8))
        self.period_slider = ttk.Scale(timeline, from_=0, to=1, variable=self.current_period, command=lambda _value: self.refresh())
        self.period_slider.grid(row=0, column=1, sticky="ew")
        ttk.Button(timeline, text=">", width=3, command=self.next_period).grid(row=0, column=2, padx=(8, 0))
        self.timeline_label = ttk.Label(timeline, text="Select a period", style="Status.TLabel")
        self.timeline_label.grid(row=1, column=0, columnspan=3, sticky="w", pady=(7, 0))

    def _build_charts(self, parent: ttk.Frame) -> None:
        lower = ttk.Frame(parent)
        lower.grid(row=2, column=0, sticky="nsew")
        lower.columnconfigure(0, weight=3)
        lower.columnconfigure(1, weight=2)
        lower.rowconfigure(0, weight=1)

        network_card = ttk.Frame(lower, style="Card.TFrame", padding=8)
        network_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        ttk.Label(network_card, text="Network state at the selected period", background=WHITE, foreground=NAVY, font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=7, pady=(4, 0))
        self.network_figure = Figure(figsize=(7.2, 5.0), dpi=100, facecolor=WHITE)
        self.network_ax = self.network_figure.add_subplot(111)
        self.network_canvas = FigureCanvasTkAgg(self.network_figure, master=network_card)
        self.network_canvas.get_tk_widget().pack(fill="both", expand=True)

        side = ttk.Frame(lower)
        side.grid(row=0, column=1, sticky="nsew")
        side.rowconfigure(0, weight=3)
        side.rowconfigure(1, weight=2)
        table_card = ttk.Frame(side, style="Card.TFrame", padding=8)
        table_card.grid(row=0, column=0, sticky="nsew", pady=(0, 12))
        ttk.Label(table_card, text="Node-level details", background=WHITE, foreground=NAVY, font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=7, pady=(4, 7))
        columns = ("node", "inventory", "backlog", "order", "profit")
        self.table = ttk.Treeview(table_card, columns=columns, show="headings", height=7)
        headings = {"node": "Node", "inventory": "Inventory", "backlog": "Backlog", "order": "Order", "profit": "Profit"}
        widths = {"node": 92, "inventory": 65, "backlog": 60, "order": 55, "profit": 70}
        for column in columns:
            self.table.heading(column, text=headings[column])
            self.table.column(column, width=widths[column], anchor="center", stretch=True)
        self.table.pack(fill="both", expand=True)

        trend_card = ttk.Frame(side, style="Card.TFrame", padding=8)
        trend_card.grid(row=1, column=0, sticky="nsew")
        ttk.Label(trend_card, text="System trend", background=WHITE, foreground=NAVY, font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=7, pady=(4, 0))
        self.trend_figure = Figure(figsize=(4.3, 2.4), dpi=100, facecolor=WHITE)
        self.trend_ax = self.trend_figure.add_subplot(111)
        self.trend_ax_units = self.trend_ax.twinx()
        self.trend_canvas = FigureCanvasTkAgg(self.trend_figure, master=trend_card)
        self.trend_canvas.get_tk_widget().pack(fill="both", expand=True)

    @staticmethod
    def _to_action(value: float, maximum: float = 100.0) -> float:
        """Map a physical stock level back into the environment's [-1, 1] action range."""
        return float(np.clip((2.0 * value / maximum) - 1.0, -1.0, 1.0))

    def _policy_actions(self, env: MultiAgentInvManagementDiv) -> dict[str, np.ndarray]:
        selected = self.policy_var.get()
        if selected == "No replenishment":
            s_level, S_level = 0.0, 0.0
        elif selected == "Conservative (s, S)":
            s_level, S_level = 18.0, 55.0
        else:
            s_level, S_level = 35.0, 80.0
        actions: dict[str, np.ndarray] = {}
        for node, name in enumerate(env.node_names):
            maximum = float(env.order_max[node])
            actions[name] = np.array([self._to_action(s_level, maximum), self._to_action(S_level, maximum)], dtype=np.float64)
        return actions

    @staticmethod
    def _shock_window(periods: int) -> tuple[int, int]:
        """Return the zero-based, inclusive-exclusive demand-shock interval."""
        start = max(3, periods // 3)
        return start, min(periods, start + 4)

    def _demand_matrix(self, periods: int) -> np.ndarray:
        if self.scenario_var.get() == "Stable demand":
            return np.full((3, periods), 5, dtype=np.int16)
        demand = np.full((3, periods), 5, dtype=np.int16)
        start, end = self._shock_window(periods)
        demand[:, start:end] = np.array([[14], [18], [12]], dtype=np.int16)
        return demand

    def run_scenario(self) -> None:
        try:
            periods = int(self.periods_var.get())
        except (tk.TclError, ValueError):
            messagebox.showwarning("Invalid period count", "Enter a whole number between 8 and 30.")
            self.periods_var.set(18)
            return
        periods = max(8, min(30, periods))
        self.periods_var.set(periods)
        config = {
            "connections": CONNECTIONS,
            "num_nodes": 6,
            "num_agents": 6,
            "num_periods": periods,
            "seed": 52,
            "demand_dist": "custom",
            "rllib_compatible_infos": False,
        }
        self.env = MultiAgentInvManagementDiv(config)
        self.env.reset(customer_demand=self._demand_matrix(periods))
        self.records = []
        for period in range(periods):
            _state, rewards, _done, _truncated, infos = self.env.step(self._policy_actions(self.env))
            node_info = {name: infos[name].copy() for name in self.env.node_names}
            self.records.append(
                PeriodRecord(
                    period=period + 1,
                    profit=float(infos["overall_profit"]),
                    inventory=float(infos["total_inventory"]),
                    backlog=float(infos["total_backlog"]),
                    rewards=float(np.mean(list(rewards.values()))),
                    node_info=node_info,
                )
            )
        self.period_slider.configure(to=max(0, periods - 1))
        self.current_period.set(0)
        self.refresh()

    def previous_period(self) -> None:
        if not self.records:
            return
        self.current_period.set(max(0, self.current_period.get() - 1))
        self.refresh()

    def next_period(self) -> None:
        if not self.records:
            return
        self.current_period.set(min(max(0, len(self.records) - 1), self.current_period.get() + 1))
        self.refresh()

    def reset_timeline(self) -> None:
        if not self.records:
            return
        self.current_period.set(0)
        self.refresh()

    def refresh(self) -> None:
        if not self.records:
            return
        index = min(max(0, int(round(self.current_period.get()))), len(self.records) - 1)
        if index != self.current_period.get():
            self.current_period.set(index)
        record = self.records[index]
        self.metric_values["Period"].configure(text=f"{record.period} / {len(self.records)}")
        self.metric_values["Period profit"].configure(text=f"{record.profit:,.1f}")
        self.metric_values["Total inventory"].configure(text=f"{record.inventory:,.0f}")
        self.metric_values["Total backlog"].configure(text=f"{record.backlog:,.0f}")
        shock_start, shock_end = self._shock_window(len(self.records))
        demand_note = "demand spike" if self.scenario_var.get() == "Demand shock" and shock_start <= index < shock_end else "normal demand"
        self.timeline_label.configure(text=f"Period {record.period}: {demand_note}; selected policy: {self.policy_var.get()}")
        self._draw_network(record)
        self._draw_table(record)
        self._draw_trend(index)

    def _draw_network(self, record: PeriodRecord) -> None:
        ax = self.network_ax
        ax.clear()
        ax.set_facecolor(WHITE)
        for parent, children in CONNECTIONS.items():
            x1, y1 = NODE_POSITIONS[parent]
            for child in children:
                x2, y2 = NODE_POSITIONS[child]
                ax.annotate("", xy=(x2, y2 + 0.055), xytext=(x1, y1 - 0.055), arrowprops={"arrowstyle": "->", "color": "#829AB1", "lw": 1.5})
        for node, name in enumerate(self.env.node_names if self.env else []):
            info = record.node_info[name]
            x, y = NODE_POSITIONS[node]
            backlog = info["backlog"]
            color = RED if backlog >= BACKLOG_CRITICAL_THRESHOLD else (AMBER if backlog >= BACKLOG_WARNING_THRESHOLD else TEAL)
            ax.scatter([x], [y], s=2650, c=color, edgecolors=WHITE, linewidths=3, zorder=3)
            ax.text(x, y + 0.025, NODE_LABELS[node], ha="center", va="center", fontsize=8, fontweight="bold", color=WHITE, zorder=4)
            ax.text(x, y - 0.025, f"I {info['inventory']:.0f} | B {info['backlog']:.0f}", ha="center", va="center", fontsize=7, color=WHITE, zorder=4)
        ax.text(0.02, 0.98, "Node colour: teal = 0 backlog, amber = 1-19 units, red = 20+ units", transform=ax.transAxes, va="top", fontsize=8, color=MUTED)
        ax.text(0.02, 0.02, "I = end-of-period inventory | B = end-of-period backlog", transform=ax.transAxes, va="bottom", fontsize=8, color=MUTED)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(0.03, 1.04)
        ax.axis("off")
        self.network_figure.tight_layout(pad=1.0)
        self.network_canvas.draw_idle()

    def _draw_table(self, record: PeriodRecord) -> None:
        for item in self.table.get_children():
            self.table.delete(item)
        for node, name in enumerate(self.env.node_names if self.env else []):
            info = record.node_info[name]
            self.table.insert("", "end", values=(NODE_LABELS[node], f"{info['inventory']:.0f}", f"{info['backlog']:.0f}", f"{info['actual order']:.0f}", f"{info['profit']:.1f}"))

    def _draw_trend(self, selected_index: int) -> None:
        ax = self.trend_ax
        units_ax = self.trend_ax_units
        ax.clear()
        units_ax.clear()
        ax.set_facecolor(WHITE)
        periods = np.arange(1, len(self.records) + 1)
        profits = np.array([entry.profit for entry in self.records])
        inventory = np.array([entry.inventory for entry in self.records])
        backlog = np.array([entry.backlog for entry in self.records])
        profit_line = ax.plot(periods, profits, color=BLUE, linewidth=2, label="Period profit")
        inventory_line = units_ax.plot(periods, inventory, color=TEAL, linewidth=1.7, label="Inventory")
        backlog_line = units_ax.plot(periods, backlog, color=RED, linewidth=1.7, label="Backlog")
        ax.axvline(selected_index + 1, color="#334E68", linestyle="--", linewidth=1)
        ax.set_xlabel("Period", fontsize=8)
        ax.set_ylabel("Profit", fontsize=8, color=BLUE)
        units_ax.set_ylabel("Units", fontsize=8, color=INK)
        ax.tick_params(axis="both", labelsize=7)
        units_ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="y", color="#E6EEF5", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        units_ax.spines["top"].set_visible(False)
        ax.legend(profit_line + inventory_line + backlog_line, [line.get_label() for line in profit_line + inventory_line + backlog_line], loc="upper right", fontsize=7, frameon=False, ncol=3)
        self.trend_figure.tight_layout(pad=1.0)
        self.trend_canvas.draw_idle()


if __name__ == "__main__":
    ISHSCMSApp().mainloop()
