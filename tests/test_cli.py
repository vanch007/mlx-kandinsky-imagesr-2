from __future__ import annotations

from pathlib import Path

from PIL import Image

from mlx_kandinsky_imagesr import cli
from test_pipeline import make_tiny_pipeline


def test_cli_help_and_parser() -> None:
    parser = cli.build_parser()
    args = parser.parse_args(["in.png", "-o", "out.png", "--upscale-factor", "2", "--quantize", "4bit"])
    assert args.input == Path("in.png")
    assert args.output == Path("out.png")
    assert args.upscale_factor == 2
    assert args.quantize == "4bit"


def test_cli_end_to_end_with_mocked_loader(monkeypatch, tmp_path: Path, capsys) -> None:
    in_path = tmp_path / "in.png"
    out_path = tmp_path / "out.png"
    Image.new("RGB", (6, 6), color=(64, 128, 192)).save(in_path)

    monkeypatch.setattr(
        cli.KandinskyImageSRPipeline,
        "from_pretrained",
        classmethod(lambda cls, *args, **kwargs: make_tiny_pipeline()),
    )

    rc = cli.main([str(in_path), "-o", str(out_path), "--upscale-factor", "4"])
    assert rc == 0
    assert out_path.is_file()
    with Image.open(out_path) as im:
        assert im.size == (24, 24)
    captured = capsys.readouterr()
    assert "Saved" in captured.out
