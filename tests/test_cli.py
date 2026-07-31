from retina_vessel_density.cli import main
from test_dataset import write_annotation, write_image


def test_validate_command_reports_pair_count(tmp_path, capsys):
    images = tmp_path / "images"
    annotations = tmp_path / "annotations"
    images.mkdir()
    annotations.mkdir()
    write_image(images / "example.png")
    write_annotation(annotations / "example.json")

    status = main(["validate", "--images", str(images), "--annotations", str(annotations)])

    assert status == 0
    assert "Validated 1 image-annotation pair" in capsys.readouterr().out


def test_analyze_command_creates_csv(tmp_path):
    images = tmp_path / "images"
    annotations = tmp_path / "annotations"
    images.mkdir()
    annotations.mkdir()
    write_image(images / "example.png")
    write_annotation(annotations / "example.json")
    output = tmp_path / "results.csv"

    status = main(
        [
            "analyze",
            "--images",
            str(images),
            "--annotations",
            str(annotations),
            "--output",
            str(output),
        ]
    )

    assert status == 0
    assert output.exists()

