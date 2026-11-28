"""Environment & Visual WeChat 4.2 diagnostic tool (--dump-regions + RapidOCR + Win32 probe)."""

from __future__ import annotations

import argparse
import ctypes
import json
import platform
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT, VisualLayoutConfig, load_config
from src.db import Database
from src.visual_adapter import (
    LocalOCR,
    VisualWeChatAdapter,
    capture_window_image,
    draw_debug_regions,
    find_wechat_window,
    verify_title_ocr,
)
from src.wechat_adapter import SELF_TEST_PREFIX, SELF_TEST_TARGET


def check_dependencies(req_path: Path | None = None) -> list[str]:
    """Check installed packages against requirements.txt."""
    path = req_path or (PROJECT_ROOT / "requirements.txt")
    missing: list[str] = []
    if not path.exists():
        return missing
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        pkg = stripped.split("==")[0].split(">=")[0].split("<=")[0].strip()
        try:
            metadata.version(pkg)
        except metadata.PackageNotFoundError:
            missing.append(pkg)
    return missing


def dump_regions_from_image(
    win_img: Any,
    layout: VisualLayoutConfig,
    ocr: LocalOCR,
    out_path: Path,
) -> tuple[str, Path]:
    """OCR top chat title and write debug_regions.png with red/green/blue calibration boxes."""
    title_text = verify_title_ocr(win_img, layout, ocr)
    annotated = draw_debug_regions(win_img, layout, title_text=title_text)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    annotated.save(out_path, format="PNG")
    return title_text, out_path


def probe_visual_environment(
    dump_regions: bool = False,
    debug_image_path: Path | None = None,
) -> dict[str, Any]:
    """Probe WeChat Win32 window, mss screenshot capability, RapidOCR, and top title OCR."""
    cfg = load_config()
    target_debug_img = debug_image_path or (cfg.paths.log_dir / "debug_regions.png")

    report: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "is_windows": sys.platform.startswith("win"),
        "adapter": cfg.wechat.adapter,
        "missing_packages": check_dependencies(),
        "weixin_running": False,
        "weixin_version": None,
        "foreground_hwnd": 0,
        "win32_hwnd": 0,
        "window_rect": None,
        "screenshot_ok": False,
        "screenshot_error": "",
        "ocr_ready": False,
        "ocr_error": "",
        "ocr_chat_title": "",
        "debug_regions_path": "",
        "diagnosis": "",
        "remediation_steps": [],
    }

    if not report["is_windows"]:
        report["diagnosis"] = "非 Windows 系统，无法探测桌面微信窗口。"
        return report

    try:
        import psutil  # type: ignore

        report["weixin_running"] = any(
            (p.info["name"] or "").lower() == "weixin.exe"
            for p in psutil.process_iter(["name"])
        )
    except Exception:
        pass

    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Tencent\Weixin") as key:
            int_version = winreg.QueryValueEx(key, "Version")[0]
            hex_str = hex(int_version)[5:]
            report["weixin_version"] = (
                f"{hex_str[0]}.{hex_str[1]}.{int(hex_str[2], 16)}.{int(hex_str[-2:], 16)}"
            )
    except Exception:
        report["weixin_version"] = None

    # Test RapidOCR availability on a tiny synthetic check regardless of window visibility
    ocr = LocalOCR()
    try:
        import numpy as np

        dummy = np.full((32, 64, 3), 240, dtype=np.uint8)
        ocr.recognize(dummy)
        report["ocr_ready"] = True
    except Exception as exc:
        report["ocr_error"] = str(exc)

    try:
        report["foreground_hwnd"] = int(ctypes.windll.user32.GetForegroundWindow() or 0)
    except Exception:
        report["foreground_hwnd"] = 0

    located = find_wechat_window()
    if located:
        hwnd, rect = located
        report["win32_hwnd"] = hwnd
        report["window_rect"] = {
            "left": rect.left,
            "top": rect.top,
            "right": rect.right,
            "bottom": rect.bottom,
            "width": rect.width,
            "height": rect.height,
        }
        try:
            win_img = capture_window_image(rect)
            report["screenshot_ok"] = True
            if report["ocr_ready"]:
                if dump_regions:
                    title, saved = dump_regions_from_image(
                        win_img, cfg.visual_layout, ocr, target_debug_img
                    )
                    report["ocr_chat_title"] = title
                    report["debug_regions_path"] = str(saved)
                else:
                    report["ocr_chat_title"] = verify_title_ocr(win_img, cfg.visual_layout, ocr)
        except Exception as exc:
            report["screenshot_error"] = str(exc)

    if report["win32_hwnd"] and report["screenshot_ok"] and report["ocr_ready"]:
        report["diagnosis"] = (
            f"纯视觉适配器就绪！已定位微信窗口 HWND={report['win32_hwnd']}，"
            f"截图与 RapidOCR 正常，当前顶部标题 OCR='{report['ocr_chat_title'] or '(未识别)'}'。"
        )
    elif not report["weixin_running"]:
        report["diagnosis"] = "微信进程 (Weixin.exe) 未启动。"
        report["remediation_steps"] = [
            "启动桌面端微信并登录账号，使主窗口可见。",
            "双击 1_check_env.bat 复查并生成 logs/debug_regions.png。",
        ]
    elif not report["win32_hwnd"]:
        if report["foreground_hwnd"] == 0:
            report["diagnosis"] = (
                "Weixin.exe 运行中，但当前环境未获取到桌面窗口（可能当前处于锁屏或隔离非交互终端会话，或微信主窗口仅最小化在托盘）。"
            )
            report["remediation_steps"] = [
                "请在你的 Windows 交互桌面上打开微信主窗口（切勿隐藏到系统托盘）。",
                "在本机桌面终端或直接双击 1_check_env.bat 运行，即可截取微信窗口生成 logs/debug_regions.png 并读取顶部标题。",
            ]
        else:
            report["diagnosis"] = "Weixin.exe 运行中，但未发现可见的微信主窗口（可能最小化到了托盘）。"
            report["remediation_steps"] = [
                "点击任务栏托盘图标唤出微信主窗口后重新运行 1_check_env.bat。",
            ]
    elif not report["screenshot_ok"]:
        report["diagnosis"] = f"已找到微信窗口，但屏幕截图失败: {report['screenshot_error']}"
        report["remediation_steps"] = [
            "确认运行在已解锁的用户交互桌面下，且未被安全软件或隔离会话拦截屏幕截取。",
        ]
    else:
        report["diagnosis"] = f"RapidOCR 初始化失败: {report['ocr_error']}"
        report["remediation_steps"] = [
            "检查 rapidocr-onnxruntime 与 onnxruntime 依赖是否完整安装。",
        ]

    return report


def format_report_text(report: dict[str, Any]) -> str:
    lines = [
        "=== wechat-twin-agent 纯视觉适配器环境诊断报告 ===",
        f"探测时间: {report['timestamp']}",
        f"操作系统: {report['os']}",
        f"Python版本: {report['python']}",
        f"当前适配器: {report['adapter']}",
        f"缺失依赖: {report['missing_packages'] or '无'}",
        f"Weixin.exe 运行中: {report['weixin_running']}",
        f"微信版本: {report['weixin_version']}",
        f"前台窗口句柄(GetForegroundWindow): {report['foreground_hwnd']}",
        f"微信 Win32 句柄: {report['win32_hwnd']}",
        f"微信窗口区域: {report['window_rect']}",
        f"截图权限可用 (mss): {report['screenshot_ok']}",
        f"本地 OCR 可用 (RapidOCR): {report['ocr_ready']}",
        f"OCR 读取顶部标题: {report['ocr_chat_title'] or '(无)'}",
        f"区域校准图路径: {report['debug_regions_path'] or '(未生成)'}",
        f"诊断结论: {report['diagnosis']}",
    ]
    if report["remediation_steps"]:
        lines.append("排查建议:")
        for idx, step in enumerate(report["remediation_steps"], start=1):
            lines.append(f"  {idx}. {step}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check Visual WeChat 4.2 environment safely.")
    parser.add_argument(
        "--dump-regions",
        action="store_true",
        help="Capture WeChat window, OCR top title, and write logs/debug_regions.png.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON output only.",
    )
    parser.add_argument(
        "--save-log",
        type=Path,
        default=PROJECT_ROOT / "logs" / "check_env.log",
        help="Path to save diagnostic output.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="ONLY when OCR top title == 文件传输助手, send 1 [Self-Test] message.",
    )
    args = parser.parse_args(argv)

    report = probe_visual_environment(dump_regions=args.dump_regions)
    self_test_result: dict[str, Any] = {"attempted": False, "ok": False, "detail": "skipped"}

    if args.self_test:
        if (
            report["win32_hwnd"]
            and report["screenshot_ok"]
            and report["ocr_ready"]
            and report["ocr_chat_title"] == SELF_TEST_TARGET
        ):
            self_test_result["attempted"] = True
            cfg = load_config()
            db = Database(cfg.paths.db_path)
            adapter = VisualWeChatAdapter(cfg, db)
            try:
                msg = f"{SELF_TEST_PREFIX} wechat-twin-agent visual adapter ok"
                adapter.send_text(SELF_TEST_TARGET, msg, is_self_test=True)
                self_test_result["ok"] = True
                self_test_result["detail"] = f"已向 {SELF_TEST_TARGET} 发送 1 条视觉自检消息"
            except Exception as exc:
                self_test_result["ok"] = False
                self_test_result["detail"] = f"自检发送失败: {exc}"
        else:
            self_test_result["detail"] = (
                f"未满足自检安全前提（当前标题 OCR={report['ocr_chat_title']!r}，须精确等于 {SELF_TEST_TARGET!r}），已跳过发送"
            )

    report["self_test"] = self_test_result

    text_output = format_report_text(report)
    if args.save_log:
        args.save_log.parent.mkdir(parents=True, exist_ok=True)
        args.save_log.write_text(
            text_output + "\n\n--- JSON ---\n" + json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(text_output)
        if args.self_test:
            print(f"自检结果: {self_test_result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
