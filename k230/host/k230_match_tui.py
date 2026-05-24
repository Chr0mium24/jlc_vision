from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path
from typing import Any

from rich.panel import Panel
from rich.table import Table

from k230_tui import (
    CLI_PATH,
    DEFAULTS,
    DEFAULT_CONFIG_PATH,
    App,
    FormField,
    KEY_ENTER,
    KEY_ESCAPE,
    is_down,
    is_up,
    read_key,
)


class MatchApp(App):
    def show_match_header(self) -> None:
        self.console.print(
            Panel(
                "[bold]JLC 比赛打靶面板[/bold]\n"
                f"配置：[cyan]{self.config_path}[/cyan]\n"
                "只保留现场常用操作：选配置、调参数、三点校准、预览命令、启动打靶、安装自启。",
                border_style="green",
            )
        )

    def menu(self) -> str:
        items = [
            ("r", "启动打靶"),
            ("p", "选择配置"),
            ("e", "快速调参数"),
            ("b", "三点中心校准"),
            ("g", "检测 GUI"),
            ("v", "预览命令"),
            ("i", "安装自启"),
            ("q", "退出"),
        ]
        keys = {key for key, _label in items}
        if not sys.stdin.isatty():
            table = Table(title="比赛菜单")
            table.add_column("按键", style="cyan", no_wrap=True)
            table.add_column("操作")
            for key, label in items:
                table.add_row(key, label)
            self.console.print(table)
            return input("请选择 [r/p/e/b/g/v/i/q] (r): ").strip().lower() or "r"

        selected = 0
        while True:
            self.console.clear()
            self.show_match_header()
            table = Table(title="比赛菜单")
            table.add_column("", style="cyan", no_wrap=True)
            table.add_column("按键", style="cyan", no_wrap=True)
            table.add_column("操作")
            for index, (key, label) in enumerate(items):
                style = "reverse" if index == selected else ""
                table.add_row(">" if index == selected else "", key, label, style=style)
            self.console.print(table)
            self.console.print("[dim]上下选择，Enter 执行，字母快速选择。[/dim]")

            raw_key = read_key()
            key = raw_key.lower()
            if is_up(raw_key):
                selected = (selected - 1) % len(items)
            elif is_down(raw_key):
                selected = (selected + 1) % len(items)
            elif raw_key in KEY_ENTER:
                return items[selected][0]
            elif raw_key == KEY_ESCAPE:
                return "q"
            elif key in keys:
                return key

    def choose_profile(self) -> int:
        path = self.select_profile_path()
        if path is None:
            return 0
        self.apply_profile(path)
        self.console.print(f"[green]已选择配置：{path}[/green]")
        return 0

    def quick_fields(self) -> list[FormField]:
        return [
            FormField("kpu_conf", "置信度", DEFAULTS.kpu_conf, "float", step=0.05, min_value=0.0, max_value=1.0),
            FormField("kpu_hz", "发送 Hz", DEFAULTS.kpu_hz, "float", step=1.0, min_value=1.0),
            FormField("outline_cycle_seconds", "单圈秒数", DEFAULTS.outline_cycle_seconds, "float", step=0.5, min_value=0.0),
            FormField("outline_points", "轮廓点数", DEFAULTS.outline_points, "int", step=8, min_value=3),
            FormField("triangle_direction", "三角方向", DEFAULTS.triangle_direction, "choice", choices=("up", "down", "left", "right")),
            FormField("lower_gap_ratio", "下纸间距", DEFAULTS.lower_gap_ratio, "float", step=0.02, min_value=0.0),
            FormField("aim_offset_x", "偏移 X", DEFAULTS.aim_offset_x, "int", step=1),
            FormField("aim_offset_y", "偏移 Y", DEFAULTS.aim_offset_y, "int", step=1),
            FormField("laser_enabled", "激光 GPIO", DEFAULTS.laser_enabled, "bool"),
            FormField("laser_pin", "激光引脚", DEFAULTS.laser_pin, "int", step=1, min_value=0),
            FormField("laser_active_high", "高电平开", DEFAULTS.laser_active_high, "bool"),
            FormField("laser_cycle_only", "一圈后断电", DEFAULTS.laser_cycle_only, "bool"),
            FormField("wait_start_button", "等板载按键", DEFAULTS.wait_start_button, "bool"),
            FormField("start_button_pin", "按键引脚", DEFAULTS.start_button_pin, "int", step=1, min_value=0),
            FormField("target_settle_ms", "稳定 ms", DEFAULTS.target_settle_ms, "int", step=100, min_value=0),
            FormField("search_while_unlocked", "未锁发点", DEFAULTS.search_while_unlocked, "bool"),
            FormField("search_x", "搜索 X", DEFAULTS.search_x, "int", step=5, min_value=0),
            FormField("search_y", "搜索 Y", DEFAULTS.search_y, "int", step=5, min_value=0),
            FormField("calib_mode", "校准模式", DEFAULTS.calib_mode, "choice", choices=("none", "three-point", "four-point")),
            FormField("calib_src_points", "源校准点", DEFAULTS.calib_src_points),
            FormField("calib_dst_points", "发送校准点", DEFAULTS.calib_dst_points),
            FormField("outline_stable_frames", "确认帧数", DEFAULTS.outline_stable_frames, "int", step=1, min_value=1),
            FormField("outline_max_jump", "最大跳变", DEFAULTS.outline_max_jump, "int", step=5, min_value=0),
            FormField("outline_missing_hold_frames", "丢失保持", DEFAULTS.outline_missing_hold_frames, "int", step=1, min_value=0),
        ]

    def edit_quick_params(self) -> int:
        values = self.run_form("比赛快速参数", self.quick_fields())
        if values is None:
            return 0
        self.update_config(values)
        if not self.dry_run:
            self.write_config()
            self.console.print(f"[green]已保存：{self.config_path}[/green]")
        else:
            self.console.print("[yellow]演练模式：参数未写入[/yellow]")
        return 0

    def target_values(self) -> dict[str, Any]:
        return self.kpu_default_values("lower-outline")

    def target_args(self) -> list[str]:
        return self.kpu_args("board-kpu-aim", self.target_values())

    def run_target(self) -> int:
        return self.run_cli(self.target_args())

    def preview_command(self) -> int:
        command = [sys.executable, "-u", str(CLI_PATH), *self.target_args()]
        self.console.print(Panel.fit(shlex.join(command), title="打靶命令", border_style="cyan"))
        return 0

    def run_gui(self) -> int:
        return self.run_cli(self.kpu_args("board-kpu-gui", self.target_values()))

    def install_autostart(self) -> int:
        args = self.kpu_args("board-kpu-autostart", self.target_values())
        args.append("--upload")
        return self.run_cli(args)

    def run(self) -> int:
        actions = {
            "r": self.run_target,
            "p": self.choose_profile,
            "e": self.edit_quick_params,
            "b": self.live_calibration,
            "g": self.run_gui,
            "v": self.preview_command,
            "i": self.install_autostart,
        }
        while True:
            choice = self.menu()
            if choice == "q":
                return 0
            action = actions.get(choice)
            if action is None:
                continue
            result = action()
            if isinstance(result, int) and result:
                self.console.print(f"[yellow]操作退出码为 {result}[/yellow]")
            if sys.stdin.isatty():
                self.console.print("\n[dim]按任意键返回比赛菜单...[/dim]")
                read_key()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Simple K230 match-day target TUI.")
    parser.add_argument("--dry-run", action="store_true", help="print commands without running them")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="JSON config path")
    args = parser.parse_args(argv)
    return MatchApp(dry_run=args.dry_run, config_path=args.config).run()


if __name__ == "__main__":
    raise SystemExit(main())
