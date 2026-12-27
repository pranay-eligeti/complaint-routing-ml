import zipfile

import pandas as pd

from complaints import prepare

HEADER = "Date received,Product,Consumer complaint narrative,Complaint ID\n"


def archive(path, *rows):
    text = HEADER + "".join(f'{d},{p},"{n}",{i}\n' for d, p, n, i in rows)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(path.stem + ".csv", text.encode("utf-8"))
    return path


def test_rows_without_a_narrative_are_left_out(tmp_path):
    path = archive(tmp_path / "a.zip", ("2026-01-02", "Mortgage", "", 1),
                   ("2026-01-02", "Mortgage", "My payment was lost", 2))

    frame = prepare.load([path])

    found = frame[["complaint_id", "product", "text"]].values.tolist()
    assert found == [[2, "Mortgage", "My payment was lost"]]


def test_texts_that_differ_only_in_redactions_numbers_and_punctuation_are_duplicates():
    a = "On XX/XX/2026 they charged me {$45.00} twice!"
    b = "on XXXX they charged me $90 twice."

    assert prepare.duplicate_key(a) == prepare.duplicate_key(b)
    assert prepare.duplicate_key(a) != prepare.duplicate_key("They never charged me")


def frame(*rows):
    return pd.DataFrame(rows, columns=["received", "product", "text", "complaint_id"]).assign(
        received=lambda f: pd.to_datetime(f.received))


def test_split_is_by_date_and_no_text_crosses_from_an_earlier_split():
    data = frame(
        ("2026-01-05", "Mortgage", "escrow was wrong", 1),
        ("2026-04-30", "Mortgage", "late fee added", 2),
        ("2026-05-01", "Mortgage", "Escrow was WRONG!!", 3),
        ("2026-05-02", "Credit card", "card was closed", 4),
        ("2026-06-01", "Credit card", "card was closed.", 5),
        ("2026-07-09", "Credit card", "interest rate doubled", 6),
    )

    parts = prepare.split(data)

    assert {name: part.complaint_id.tolist() for name, part in parts.items()} == {
        "train": [1, 2], "validation": [4], "test": [6]}
    keys = [set(part.text.map(prepare.duplicate_key)) for part in parts.values()]
    assert not (keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2])


def test_a_duplicate_keeps_its_earliest_copy_whatever_the_file_order():
    data = frame(("2026-05-10", "Mortgage", "same words", 2), ("2026-01-10", "Mortgage", "same words", 1))

    parts = prepare.split(data)

    assert parts["train"].complaint_id.tolist() == [1] and parts["validation"].empty
