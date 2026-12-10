#!/usr/bin/env python3
"""CleanIq desktop workspace. Tk stays on the UI thread; models are opt-in."""

import copy
import json
import logging
import os
import queue
import re
import threading
import webbrowser
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import customtkinter as ctk
from tkinterdnd2 import DND_FILES, TkinterDnD

from src.cleaner import HybridCleaner
from src.utils import (
    SUPPORTED_EXTENSIONS,
    load_dataset,
    get_logger,
    discover_dataset_files,
)

ctk.set_appearance_mode("dark")
C = {
    "bg": "#0B111B",
    "panel": "#111C2B",
    "card": "#172538",
    "border": "#273950",
    "text": "#EDF2F5",
    "muted": "#98A9BB",
    "accent": "#7DE0C1",
    "hover": "#A3EBD5",
    "warning": "#F3C778",
    "error": "#FF8F98",
}


def supported(path):
    return path.is_file() and (
        path.suffix.lower() in SUPPORTED_EXTENSIONS
        or path.name.lower().endswith(".xes.gz")
    )


class FileEntry:
    def __init__(self, path):
        self.path = path
        self.status = "Queued"
        self.result = None
        self.error = ""


class FileCard(ctk.CTkFrame):
    def __init__(self, master, entry, app):
        super().__init__(
            master,
            fg_color=C["card"],
            corner_radius=10,
            border_width=1,
            border_color=C["border"],
        )
        self.entry = entry
        self.app = app
        self.columnconfigure(0, weight=1)
        name = ctk.CTkLabel(
            self,
            text=entry.path.name,
            font=("Segoe UI", 14, "bold"),
            text_color=C["text"],
            anchor="w",
        )
        name.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 0))
        name.bind("<Button-1>", lambda _: app.select(entry))
        self.detail = ctk.CTkLabel(
            self,
            text=f"{entry.path.suffix.upper().lstrip('.')}  /  {entry.path.stat().st_size / 1024**2:.2f} MB",
            font=("Segoe UI", 11),
            text_color=C["muted"],
            anchor="w",
        )
        self.detail.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 12))
        self.badge = ctk.CTkLabel(
            self, text="Queued", text_color=C["muted"], font=("Segoe UI", 11, "bold")
        )
        self.badge.grid(row=0, column=1, padx=12)
        self.action = ctk.CTkButton(
            self,
            text="Preview",
            width=82,
            height=28,
            fg_color=C["border"],
            command=lambda: app.preview(entry),
        )
        self.action.grid(row=1, column=1, padx=12)
        self.select_button = ctk.CTkButton(
            self,
            text="Select",
            width=76,
            height=28,
            fg_color=C["border"],
            command=lambda: app.select(entry),
        )
        self.select_button.grid(row=1, column=2, padx=(0, 10), pady=(0, 5))
        self.remove = ctk.CTkButton(
            self,
            text="×",
            width=28,
            height=28,
            fg_color="transparent",
            text_color=C["muted"],
            hover_color=C["border"],
            command=lambda: app.remove(entry),
        )
        self.remove.grid(row=0, column=2, padx=(0, 10))
        self.bar = ctk.CTkProgressBar(
            self,
            height=3,
            progress_color=C["accent"],
            fg_color=C["card"],
            mode="indeterminate",
        )
        self.bar.grid(row=2, column=0, columnspan=3, sticky="ew")
        self.bar.set(0)

    def refresh(self):
        entry = self.entry
        selected = self.app.selected_entry is entry
        self.configure(border_color=C["accent"] if selected else C["border"])
        self.select_button.configure(
            text="Selected" if selected else "Select",
            state="disabled" if self.app.running else "normal",
        )
        color = (
            C["error"]
            if entry.status == "Failed"
            else C["warning"]
            if entry.status == "Review needed"
            else C["accent"]
            if entry.status == "Prepared"
            else C["muted"]
        )
        self.badge.configure(text=entry.status, text_color=color)
        self.remove.configure(state="disabled" if self.app.running else "normal")
        if entry.status == "Preparing":
            self.bar.start()
            self.detail.configure(
                text="Profiling, formatting and checking the dataset…",
                text_color=C["muted"],
            )
            self.action.configure(state="disabled")
            return
        self.bar.stop()
        self.bar.set(1 if entry.result else 0)
        self.action.configure(state="normal")
        if entry.result:
            result = entry.result
            detail = f"{result.accepted_rows:,} accepted  /  {result.review_rows:,} for review"
            if result.excluded_rows:
                detail += f"  /  {result.excluded_rows:,} excluded"
            self.detail.configure(text=detail, text_color=C["muted"])
            self.action.configure(
                text="Outputs", command=lambda: self.app.show_outputs(entry)
            )
        if entry.error:
            self.detail.configure(text=entry.error[:110], text_color=C["error"])


class LogHandler(logging.Handler):
    def __init__(self, app):
        super().__init__(logging.INFO)
        self.app = app

    def emit(self, record):
        text = re.sub(
            r"\[/?(?:bold )?(?:red|green|yellow|cyan|magenta|dim|/)[^\]]*\]",
            "",
            record.getMessage(),
        )
        self.app.events.put(("log", text))


class CleanIqApp(TkinterDnD.Tk):
    def __init__(self):
        super().__init__()
        self.title("CleanIq · Dataset preparation")
        self.geometry("1220x840")
        self.minsize(960, 700)
        self.configure(bg=C["bg"])
        self.entries = []
        self.selected_entry = None
        self.cards = {}
        self.events = queue.Queue()
        self.running = False
        self.cancel = threading.Event()
        self.executor = None
        self.schema_config = {}
        self.protocol("WM_DELETE_WINDOW", self.close)
        self._build()
        self.logger = get_logger()
        self.handler = LogHandler(self)
        self.logger.addHandler(self.handler)
        self.poll_id = self.after(50, self.poll)

    def label(self, master, text, size=12, color=None, **kwargs):
        return ctk.CTkLabel(
            master,
            text=text,
            font=("Segoe UI", size),
            text_color=color or C["text"],
            **kwargs,
        )

    def button(self, master, text, command, primary=False, **kwargs):
        return ctk.CTkButton(
            master,
            text=text,
            command=command,
            fg_color=C["accent"] if primary else C["card"],
            hover_color=C["hover"] if primary else C["border"],
            text_color=C["bg"] if primary else C["text"],
            corner_radius=8,
            font=("Segoe UI", 12, "bold"),
            **kwargs,
        )

    def _build(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        header = ctk.CTkFrame(self, fg_color=C["panel"], corner_radius=0)
        header.grid(row=0, column=0, sticky="ew")
        self.label(header, "CleanIq", 25, C["accent"]).pack(
            side="left", padx=(24, 18), pady=20
        )
        self.label(header, "DATASET PREPARATION WORKSPACE", 11, C["muted"]).pack(
            side="left"
        )
        self.label(header, "LOCAL PROCESSING", 11, C["accent"]).pack(
            side="right", padx=24
        )
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.grid(row=1, column=0, sticky="nsew", padx=22, pady=18)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, minsize=292)
        body.rowconfigure(1, weight=1)
        intro = ctk.CTkFrame(
            body,
            fg_color=C["panel"],
            corner_radius=12,
            border_width=1,
            border_color=C["border"],
        )
        intro.grid(row=0, column=0, sticky="ew", padx=(0, 16), pady=(0, 14))
        self.label(
            intro, "From messy files to a clear next step.", 21, anchor="w"
        ).pack(fill="x", padx=20, pady=(18, 4))
        self.label(
            intro,
            "Format consistently. Preserve uncertain values. Review before Power BI.",
            12,
            C["muted"],
            anchor="w",
        ).pack(fill="x", padx=20)
        self.label(
            intro,
            "Drop files here · CSV / Excel / Parquet / Feather / JSON / XES",
            11,
            C["muted"],
            anchor="w",
        ).pack(fill="x", padx=20, pady=(10, 14))
        intro.drop_target_register(DND_FILES)
        intro.dnd_bind("<<Drop>>", self.drop)
        controls = ctk.CTkFrame(intro, fg_color="transparent")
        controls.pack(fill="x", padx=20, pady=(0, 18))
        self.button(controls, "Choose files", self.browse_files, width=116).pack(
            side="left"
        )
        self.button(controls, "Add folder", self.browse_folder, width=104).pack(
            side="left", padx=8
        )
        self.label(controls, "Source files stay unchanged", 11, C["accent"]).pack(
            side="right"
        )
        listing = ctk.CTkFrame(body, fg_color=C["panel"], corner_radius=12)
        listing.grid(row=1, column=0, sticky="nsew", padx=(0, 16))
        listing.columnconfigure(0, weight=1)
        listing.rowconfigure(1, weight=1)
        titlebar = ctk.CTkFrame(listing, fg_color="transparent")
        titlebar.grid(row=0, column=0, sticky="ew", padx=18, pady=12)
        self.queue_label = self.label(titlebar, "FILE QUEUE · 0", 12)
        self.queue_label.pack(side="left")
        self.button(
            titlebar, "Clear finished", self.clear_finished, width=106, height=28
        ).pack(side="right")
        self.clear_selection_button = self.button(
            titlebar,
            "Clear selection",
            lambda: self.select(None),
            width=112,
            height=28,
            state="disabled",
        )
        self.clear_selection_button.pack(side="right", padx=6)
        self.listing = ctk.CTkScrollableFrame(listing, fg_color="transparent")
        self.listing.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 8))
        self.listing.columnconfigure(0, weight=1)
        self.empty = self.label(
            self.listing,
            "Your next dataset starts here.\nAdd a file to inspect a preview and prepare its exports.",
            14,
            C["muted"],
        )
        self.empty.grid(row=0, column=0, pady=50)
        self._settings(body)
        footer = ctk.CTkFrame(self, fg_color="transparent")
        footer.grid(row=2, column=0, sticky="ew", padx=22, pady=(0, 12))
        self.summary = self.label(
            footer, "Ready when you are · Models are off", 12, C["muted"]
        )
        self.summary.pack(side="left")
        self.start_button = self.button(
            footer, "Prepare datasets", self.start, primary=True, width=190, height=42
        )
        self.start_button.pack(side="right")
        self.stop_button = self.button(
            footer,
            "Stop queued files",
            self.stop,
            width=150,
            height=42,
            state="disabled",
        )
        self.stop_button.pack(side="right", padx=10)
        self.log = ctk.CTkTextbox(
            self,
            height=105,
            fg_color=C["panel"],
            text_color=C["muted"],
            font=("Consolas", 10),
            corner_radius=10,
        )
        self.log.grid(row=3, column=0, sticky="ew", padx=22, pady=(0, 18))
        self.log.configure(state="disabled")

    def _settings(self, body):
        panel = ctk.CTkScrollableFrame(
            body, width=264, fg_color=C["panel"], corner_radius=12
        )
        panel.grid(row=0, column=1, rowspan=2, sticky="nsew")
        self.label(panel, "PREPARATION SETTINGS", 12, C["accent"]).pack(
            anchor="w", padx=12, pady=(16, 14)
        )
        self.label(panel, "Output formats", 12).pack(anchor="w", padx=12)
        self.csv = ctk.BooleanVar(value=True)
        self.excel = ctk.BooleanVar(value=False)
        self.partitions = ctk.BooleanVar(value=False)
        self.html_report = ctk.BooleanVar(value=False)
        self.json_report = ctk.BooleanVar(value=False)
        self.powerbi_manifest = ctk.BooleanVar(value=False)
        self.excel_filters = ctk.BooleanVar(value=False)
        self.sales_totals = ctk.BooleanVar(value=False)
        self.deduplicate = ctk.BooleanVar(value=False)
        self.ml = ctk.BooleanVar(value=False)
        self.dl = ctk.BooleanVar(value=False)
        self.impute = ctk.BooleanVar(value=False)
        for text, var in (
            ("CSV · Power BI import", self.csv),
            ("Formatted Excel workbook", self.excel),
            ("Accepted + review partitions", self.partitions),
            ("HTML cleaning report", self.html_report),
            ("JSON audit report", self.json_report),
            ("Power BI import manifest", self.powerbi_manifest),
            ("Excel header filters", self.excel_filters),
        ):
            ctk.CTkCheckBox(
                panel,
                text=text,
                variable=var,
                text_color=C["text"],
                font=("Segoe UI", 11),
                fg_color=C["accent"],
                checkmark_color=C["bg"],
                checkbox_width=17,
                checkbox_height=17,
            ).pack(anchor="w", padx=12, pady=6)
        self.label(panel, "Destination folder", 12).pack(
            anchor="w", padx=12, pady=(18, 5)
        )
        self.output = ctk.StringVar(value=str(Path(__file__).parent / "reports"))
        ctk.CTkEntry(
            panel,
            textvariable=self.output,
            width=244,
            fg_color=C["card"],
            border_color=C["border"],
        ).pack(padx=12)
        self.button(
            panel, "Choose destination", self.pick_output, height=28, width=244
        ).pack(padx=12, pady=6)
        self.label(panel, "Schema & locale", 12).pack(anchor="w", padx=12, pady=(14, 5))
        self.schema_label = self.label(
            panel, "Automatic · conservative defaults", 10, C["muted"]
        )
        self.schema_label.pack(anchor="w", padx=12)
        self.button(
            panel, "Load JSON configuration", self.pick_config, height=28, width=244
        ).pack(padx=12, pady=6)
        self.sheet = ctk.StringVar(value="0")
        self.label(panel, "Excel sheet · name or index", 10, C["muted"]).pack(
            anchor="w", padx=12
        )
        ctk.CTkEntry(
            panel,
            textvariable=self.sheet,
            width=244,
            fg_color=C["card"],
            border_color=C["border"],
        ).pack(padx=12, pady=5)
        self.label(panel, "Optional transformations", 12).pack(
            anchor="w", padx=12, pady=(14, 5)
        )
        for text, var in (
            ("Remove exact duplicate rows", self.deduplicate),
            ("Calculate missing sales totals", self.sales_totals),
            ("Statistical outlier detection", self.ml),
            ("Fill missing values with estimates", self.impute),
            ("Use trained anomaly model", self.dl),
        ):
            ctk.CTkCheckBox(
                panel,
                text=text,
                variable=var,
                text_color=C["muted"],
                font=("Segoe UI", 10),
                checkbox_width=16,
                checkbox_height=16,
            ).pack(anchor="w", padx=12, pady=6)
        self.label(
            panel,
            "Sales totals use quantity × unit price.\nEnable only when that rule applies.",
            10,
            C["muted"],
            justify="left",
        ).pack(anchor="w", padx=12, pady=(5, 16))
        self.exclude_rows = ctk.BooleanVar(value=False)
        self.exclude_min_fields = ctk.StringVar(value="1")
        self.exclude_columns = ctk.StringVar()
        ctk.CTkCheckBox(
            panel,
            text="Exclude rows with data issues",
            variable=self.exclude_rows,
            command=self.update_exclusion_controls,
        ).pack(anchor="w", padx=12, pady=(0, 8))
        self.exclusion_controls = ctk.CTkFrame(panel, fg_color="transparent")
        self.label(self.exclusion_controls, "Minimum problem fields per row", 11).pack(
            anchor="w"
        )
        ctk.CTkEntry(
            self.exclusion_controls, textvariable=self.exclude_min_fields, width=65
        ).pack(anchor="w", pady=(2, 6))
        self.label(
            self.exclusion_controls, "Columns to check · blank checks all", 11
        ).pack(anchor="w")
        ctk.CTkEntry(
            self.exclusion_controls,
            textvariable=self.exclude_columns,
            width=235,
            placeholder_text="Transaction Date, Payment Method",
        ).pack(anchor="w", pady=(2, 6))
        self.label(
            self.exclusion_controls,
            "Checks remaining blanks, error markers,\nand invalid values. Excluded rows stay\nin the review export when selected.",
            10,
            C["muted"],
            justify="left",
        ).pack(anchor="w")

    def update_exclusion_controls(self):
        if self.exclude_rows.get():
            self.exclusion_controls.pack(anchor="w", padx=12, pady=(0, 12))
        else:
            self.exclusion_controls.pack_forget()

    def add_files(self, paths):
        if self.running:
            return
        existing = {e.path for e in self.entries}
        for path in paths:
            path = Path(path).resolve()
            if path not in existing and supported(path):
                entry = FileEntry(path)
                self.entries.append(entry)
                self.cards[id(entry)] = FileCard(self.listing, entry, self)
                existing.add(path)
        self.reflow()

    def reflow(self):
        self.empty.grid_remove()
        for i, entry in enumerate(self.entries):
            self.cards[id(entry)].grid(row=i, column=0, sticky="ew", padx=6, pady=5)
        if not self.entries:
            self.empty.grid(row=0, column=0, pady=50)
        self.queue_label.configure(text=f"FILE QUEUE · {len(self.entries)}")
        self.update_selection_controls()

    def select(self, entry):
        if self.running:
            return
        self.selected_entry = None if self.selected_entry is entry else entry
        self.update_selection_controls()
        for card in self.cards.values():
            card.refresh()

    def update_selection_controls(self):
        selected = self.selected_entry is not None
        self.start_button.configure(
            text="Prepare selected" if selected else "Prepare datasets"
        )
        self.clear_selection_button.configure(
            state="normal" if selected and not self.running else "disabled"
        )

    def drop(self, event):
        self.add_files([Path(p) for p in self.tk.splitlist(event.data)])

    def browse_files(self):
        extensions = " ".join("*" + ext for ext in sorted(SUPPORTED_EXTENSIONS))
        paths = filedialog.askopenfilenames(
            title="Select datasets",
            filetypes=[("Datasets", extensions), ("All files", "*.*")],
        )
        self.add_files(paths)

    def browse_folder(self):
        if path := filedialog.askdirectory(title="Select dataset folder"):
            destination = Path(self.output.get()).resolve()
            self.add_files(
                discover_dataset_files(Path(path), excluded_dirs=(destination,))
            )

    def remove(self, entry):
        if not self.running:
            if self.selected_entry is entry:
                self.selected_entry = None
            self.cards.pop(id(entry)).destroy()
            self.entries.remove(entry)
            self.reflow()

    def clear_finished(self):
        for entry in list(self.entries):
            if entry.status not in {"Queued", "Preparing"}:
                self.remove(entry)

    def pick_output(self):
        if path := filedialog.askdirectory(title="Output folder"):
            self.output.set(path)

    def pick_config(self):
        if path := filedialog.askopenfilename(
            filetypes=[("JSON configuration", "*.json")]
        ):
            try:
                config = json.loads(Path(path).read_text(encoding="utf-8-sig"))
                if not isinstance(config, dict):
                    raise ValueError("Configuration must be an object")
                self.schema_config = config
                self.schema_label.configure(text=Path(path).name)
            except (ValueError, OSError) as exc:
                messagebox.showerror("Configuration", str(exc))

    def config_snapshot(self):
        config = copy.deepcopy(self.schema_config)
        report_formats = [
            fmt
            for fmt, option in (("html", self.html_report), ("json", self.json_report))
            if option.get()
        ]
        config.update(
            apply_ml=self.ml.get() or self.impute.get(),
            apply_dl=self.dl.get(),
            impute_missing=self.impute.get(),
            generate_report=bool(report_formats),
            generate_markdown_report=False,
            report_formats=report_formats,
        )
        config.setdefault("rules", {})["remove_duplicates"] = self.deduplicate.get()
        config["rules"]["derive_sales_totals"] = self.sales_totals.get()
        config.setdefault("export", {}).update(
            export_mode="both" if self.partitions.get() else "single",
            include_csv=self.csv.get(),
            include_excel=self.excel.get(),
            excel_enable_filters=self.excel.get() and self.excel_filters.get(),
            include_powerbi_manifest=self.powerbi_manifest.get(),
            exclude_rows_min_issues=None,
            exclude_rows_columns=[],
        )
        if self.exclude_rows.get():
            minimum = self.exclude_min_fields.get().strip()
            if not minimum.isdecimal() or int(minimum) < 1:
                raise ValueError(
                    "Enter a positive whole number for minimum problem fields."
                )
            config["export"]["exclude_rows_min_issues"] = int(minimum)
            config["export"]["exclude_rows_columns"] = [
                name.strip()
                for name in self.exclude_columns.get().split(",")
                if name.strip()
            ]
        sheet = self.sheet.get().strip()
        config.setdefault("load", {})["sheet_name"] = (
            int(sheet) if sheet.isdigit() else sheet
        )
        return config

    def start(self):
        if self.running:
            return
        pending = (
            [self.selected_entry]
            if self.selected_entry
            else [e for e in self.entries if e.status == "Queued"]
        )
        if not pending and len(self.entries) == 1:
            pending = self.entries.copy()
        if not pending:
            messagebox.showinfo(
                "Choose a dataset",
                "Select a dataset to prepare again."
                if self.entries
                else "Choose a file before preparing datasets.",
            )
            return
        if not self.csv.get() and not self.excel.get():
            messagebox.showerror("Output format", "Select CSV, Excel, or both.")
            return
        output = Path(self.output.get()).expanduser().resolve()
        try:
            config = self.config_snapshot()
            output.mkdir(parents=True, exist_ok=True)
        except ValueError as exc:
            messagebox.showerror("Preparation settings", str(exc))
            return
        except OSError as exc:
            messagebox.showerror("Output folder", str(exc))
            return
        self.running = True
        self.update_selection_controls()
        self.cancel.clear()
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.summary.configure(
            text="Preparing · uncertain values are retained for review"
        )
        for card in self.cards.values():
            card.refresh()
        threading.Thread(
            target=self.worker, args=(pending, config, output), daemon=True
        ).start()

    def worker(self, entries, config, output):
        # No Tk variables or widgets are read on this thread.
        try:
            with ThreadPoolExecutor(
                max_workers=1 if config["apply_dl"] else min(2, len(entries))
            ) as executor:
                self.executor = executor
                futures = [
                    executor.submit(self.prepare, entry, copy.deepcopy(config), output)
                    for entry in entries
                ]
                for future in as_completed(futures):
                    future.result()
        except Exception as exc:
            self.events.put(("log", f"Preparation interrupted: {exc}"))
        finally:
            self.executor = None
            self.events.put(("finished", None))

    def prepare(self, entry, config, output):
        if self.cancel.is_set():
            return
        self.events.put(("status", (entry, "Preparing")))
        try:
            result = HybridCleaner(config, output).clean_file(str(entry.path))
            self.events.put(("result", (entry, result)))
        except Exception as exc:
            self.events.put(("error", (entry, str(exc))))

    def stop(self):
        self.cancel.set()
        self.stop_button.configure(state="disabled")
        self.summary.configure(
            text="Finishing active files · queued files will stay queued"
        )

    def poll(self):
        # Bound each drain to keep a busy logger from starving Tk events.
        for _ in range(100):
            try:
                event, payload = self.events.get_nowait()
            except queue.Empty:
                break
            if event == "log":
                self.log.configure(state="normal")
                self.log.insert("end", payload + "\n")
                if int(self.log.index("end-1c").split(".")[0]) > 1000:
                    self.log.delete("1.0", "200.0")
                self.log.see("end")
                self.log.configure(state="disabled")
            elif event == "status":
                entry, entry.status = payload
                self.cards[id(entry)].refresh()
            elif event in {"result", "error"}:
                entry, value = payload
                if event == "result" and value.success:
                    entry.result = value
                    entry.error = ""
                    entry.status = "Review needed" if value.review_rows else "Prepared"
                else:
                    entry.error = value.error_message if event == "result" else value
                    entry.status = "Failed"
                self.cards[id(entry)].refresh()
            elif event == "finished":
                self.running = False
                self.update_selection_controls()
                self.start_button.configure(state="normal")
                self.stop_button.configure(state="disabled")
                for card in self.cards.values():
                    card.refresh()
                done = [e for e in self.entries if e.result]
                self.summary.configure(
                    text=f"{len(done)} prepared · {sum(e.result.review_rows for e in done):,} rows need review"
                )
        self.poll_id = self.after(50, self.poll)

    def preview(self, entry):
        try:
            config = self.config_snapshot()
            table = load_dataset(
                entry.path, max_rows=20, silent=True, **config.get("load", {})
            )
            window = ctk.CTkToplevel(self)
            window.title("Source preview · " + entry.path.name)
            window.geometry("920x420")
            self.label(
                window, "Source preview · first 20 rows · no cleaning applied", 14
            ).pack(padx=18, pady=14)
            frame = ctk.CTkFrame(window)
            frame.pack(fill="both", expand=True, padx=18, pady=(0, 18))
            frame.columnconfigure(0, weight=1)
            frame.rowconfigure(0, weight=1)
            tree = ttk.Treeview(
                frame,
                columns=[str(i) for i in range(len(table.columns))],
                show="headings",
            )
            tree.grid(row=0, column=0, sticky="nsew")
            for i, name in enumerate(table.columns):
                tree.heading(str(i), text=str(name))
                tree.column(str(i), width=150)
            for row in table.itertuples(index=False, name=None):
                tree.insert("", "end", values=[str(value) for value in row])
            vertical = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
            horizontal = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
            vertical.grid(row=0, column=1, sticky="ns")
            horizontal.grid(row=1, column=0, sticky="ew")
            tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        except Exception as exc:
            messagebox.showerror("Source preview", str(exc))

    def show_outputs(self, entry):
        window = ctk.CTkToplevel(self)
        window.title("Prepared outputs · " + entry.path.name)
        window.geometry("540x500")
        panel = ctk.CTkScrollableFrame(window, fg_color=C["panel"])
        panel.pack(fill="both", expand=True, padx=18, pady=18)
        self.label(panel, "Review, reconcile, then import into Power BI.", 14).pack(
            pady=(4, 14)
        )
        for label, attr in (
            ("Cleaned CSV", "cleaned_csv_path"),
            ("Cleaned Excel", "cleaned_excel_path"),
            ("Accepted CSV", "strict_csv_path"),
            ("Accepted Excel", "strict_excel_path"),
            ("Review CSV", "review_csv_path"),
            ("Review Excel", "review_excel_path"),
            ("HTML cleaning report", "report_path"),
            ("JSON audit report", "audit_json_path"),
            ("Power BI import manifest", "powerbi_manifest_path"),
        ):
            path = getattr(entry.result, attr)
            if path:
                self.button(
                    panel, label, lambda p=path: self.open_path(p), width=450
                ).pack(pady=5)

    def open_path(self, path):
        try:
            if path.suffix == ".html":
                webbrowser.open(path.resolve().as_uri())
            elif os.name == "nt":
                os.startfile(str(path))
            else:
                webbrowser.open(path.resolve().as_uri())
        except OSError as exc:
            messagebox.showerror("Open output", str(exc))

    def close(self):
        if self.running:
            messagebox.showinfo(
                "Preparation is active",
                "Use Stop queued files and wait for active files to finish before closing.",
            )
            return
        self.after_cancel(self.poll_id)
        self.logger.removeHandler(self.handler)
        self.handler.close()
        self.destroy()


if __name__ == "__main__":
    CleanIqApp().mainloop()
