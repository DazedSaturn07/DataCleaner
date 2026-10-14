import pandas as pd

from src.cleaner import HybridCleaner
from src.utils import load_dataset, setup_logging


def _write_messy_imdb_csv(path):
    # Byte-level fixture keeps the dirty Windows-1252 header exact while this
    # test file itself remains ASCII.
    content = b"\n".join(
        [
            b"IMBD title ID;Original titl\xca;Release year;Genr\xeb\xa8;Duration;Country;Content Rating;Director;;Income; Votes ;Score,,,,",
            b"tt0071562;The Godfather: Part II;1975-09-25;Crime, Drama;220;U.S.A.;R;Francis Ford Coppola;;$ 4o8,35,783;1.098.714;9,0",
            b"tt0080684;Star Wars: Episode V - The Empire Strikes Back;1980-09-19;Action, Adventure, Fantasy;Not Applicable;USA;PG;Irvin Kershner;;$ 549265501;1.132.073;8,7.00E+00,",
            b";;;;;;;;;;;",
            b"tt0120737;The Lord of the Rings: The Fellowship of the Ring;2002-01-18;Action, Adventure, Drama;178c;New Zesland;PG-13;Peter Jackson;;$ 887934303;1.619.920;8.8,,",
            b"tt0034583;Casablanca;21-11-46;Drama, Romance, War;102;USA;PG;Michael Curtiz;;$ 4374761;509.953;8.3,,",
            b"tt0059578;Per qualche dollaro in pi\xc3\xb9;1965-12-20;Western;132;Italy;R;Sergio Leone;;$ 15000000;226.039;7.4,,,,",
        ]
    )
    path.write_bytes(content + b"\n")


def test_load_dataset_detects_semicolon_imdb_export_with_dirty_commas(tmp_path):
    csv_path = tmp_path / "messy_imdb.csv"
    _write_messy_imdb_csv(csv_path)

    df = load_dataset(csv_path, silent=True)

    assert df.shape[1] == 12
    assert list(df.columns[:4]) == [
        "IMBD title ID",
        "Original titl\u00ca",
        "Release year",
        "Genr\u00eb\u00a8",
    ]
    assert "Score,,,," in df.columns
    assert "IMBD title ID;Original titl\u00ca;Release year" not in df.columns


def test_cleaner_repairs_messy_imdb_export_without_retraining(tmp_path):
    setup_logging(log_to_file=False)
    csv_path = tmp_path / "messy_imdb.csv"
    _write_messy_imdb_csv(csv_path)

    output_dir = tmp_path / "cleaned"
    cleaner = HybridCleaner(
        output_dir=output_dir,
        config={
            "apply_ml": False,
            "apply_dl": False,
            "generate_report": False,
            "export": {"export_mode": "single"},
        },
    )

    result = cleaner.clean_file(str(csv_path), output_name="messy_imdb_fixed")
    cleaned = pd.read_csv(result.cleaned_csv_path)

    assert result.success is True
    assert len(cleaned) == 5
    # The generic engine must not guess movie-specific aliases, OCR repairs,
    # currency units, or a two-digit century. Preserve those tokens for review.
    assert "imbd_title_id" in cleaned.columns
    assert "$ 4o8,35,783" in cleaned["income"].tolist()
    assert "178c" in cleaned["duration"].tolist()
    assert "21-11-46" in cleaned["release_year"].astype(str).tolist()
    assert result.review_rows > 0
