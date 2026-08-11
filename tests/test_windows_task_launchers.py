"""Regression checks for the Windows paper-trading task launchers."""

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
WINDOWS_DIR = ROOT / "platforms" / "windows"


class WindowsTaskLauncherTest(unittest.TestCase):
    def _launcher(self, name: str) -> str:
        # The batch files deliberately use the Windows GBK code page.
        return (WINDOWS_DIR / name).read_text(encoding="gbk")

    def test_launchers_use_installed_python314_before_py_fallback(self):
        modules = {
            "run_auto_fills.bat": "src.paper_trading.auto_fills",
            "run_evening_loop.bat": "src.paper_trading.evening_loop",
        }
        for filename, module in modules.items():
            with self.subTest(filename=filename):
                text = self._launcher(filename)
                self.assertIn(
                    r"%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe",
                    text,
                )
                self.assertIn('if exist "%PYTHON314%"', text)
                self.assertIn(f'-B -m {module}', text)
                self.assertIn("exit /b %ERRORLEVEL%", text)

    def test_registration_does_not_claim_late_open_backfill(self):
        text = (WINDOWS_DIR / "register_auto_fills.ps1").read_text(
            encoding="utf-8-sig"
        )
        self.assertNotIn("降级为今开价口径", text)
        self.assertIn("不用今开倒填", text)


if __name__ == "__main__":
    unittest.main()
