import argparse
import json
import logging
import random
import socket
import sys
from dataclasses import dataclass, field
from pathlib import Path

from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation


@dataclass
class Config:
    input_dir: Path
    output_path: Path
    seed: int
    per_cell: int = 15
    dedup_across_files: bool = False
    languages: dict = field(default_factory=lambda: {
        "ar": "Arabic",
        "bn": "Bengali",
        "ko": "Korean",
        "ru": "Russian",
        "te": "Telugu",
    })
    source_files: list = field(default_factory=lambda: [
        ("xor_train_retrieve_eng_span.jsonl", "XOR Train Eng Span", "English to target"),
        ("xor_dev_retrieve_eng_span_v1_1.jsonl", "XOR Dev Eng Span", "English to target"),
        ("xor_train_full.jsonl", "XOR Train Full", "Target to English"),
        ("xor_dev_full_v1_1.jsonl", "XOR Dev Full", "Target to English"),
    ])

    json_columns: list = field(default_factory=lambda: [
        "id", "question", "answers", "lang", "split", "answers_translated",
    ])
    label_options: tuple = ("Correct", "Incorrect")

    script_fonts: dict = field(default_factory=lambda: {
        "bn": "Nirmala UI",
        "ko": "Malgun Gothic",
        "te": "Nirmala UI",
    })

    script_columns: tuple = ("question", "answers", "answers_translated")


def setup_logging():
    host = socket.gethostname()
    logging.basicConfig(
        level=logging.INFO,
        format=f"%(asctime)s [{host}] %(levelname)s %(message)s",
        stream=sys.stdout,
    )
    return logging.getLogger("annotation")

def read_jsonl(path, log):
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number} is not valid JSON: {error}") from error
    log.info("read %d records from %s", len(records), path)
    return records


def check_keys(records, path, required_keys):
    for index, record in enumerate(records):
        missing = [key for key in required_keys if key not in record]
        if missing:
            raise KeyError(f"{path} record {index} (id={record.get('id')}) is missing keys {missing}")


def draw_samples(config, data_by_file, log):
    samples = {}
    for lang in config.languages:
        used_ids = set()
        blocks = []
        for file_name, label, direction in config.source_files:
            pool = [r for r in data_by_file[file_name] if r["lang"] == lang]
            if config.dedup_across_files:
                pool = [r for r in pool if str(r["id"]) not in used_ids]
            pool.sort(key=lambda r: str(r["id"]))
            empty_translations = sum(1 for r in pool if not r.get("answers_translated"))
            log.info("pool lang=%s file=%s size=%d empty_translations=%d",
                     lang, file_name, len(pool), empty_translations)
            if len(pool) < config.per_cell:
                raise ValueError(f"only {len(pool)} questions for lang={lang} in {file_name}, need {config.per_cell}")
            cell_rng = random.Random(f"{config.seed}|{lang}|{file_name}")
            drawn = cell_rng.sample(pool, config.per_cell)
            used_ids.update(str(r["id"]) for r in drawn)
            blocks.append((file_name, label, direction, drawn))
            log.info("drew %d for lang=%s file=%s", len(drawn), lang, file_name)
        samples[lang] = blocks
    return samples


def cell_text(value):
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return "" if value is None else str(value)


def write_workbook(config, samples, log):
    columns = ["source_file"] + config.json_columns + ["label"]
    label_col = len(columns)
    widths = {"source_file": 38, "id": 22, "question": 50, "answers": 32, "lang": 7,
              "split": 8, "answers_translated": 32, "label": 13}

    base_font = Font(name="Arial", size=11)
    header_font = Font(name="Arial", size=11, bold=True, color="FFFFFF")
    header_fill = PatternFill("solid", start_color="2B3A5C")
    block_font = Font(name="Arial", size=11, bold=True)
    block_fill = PatternFill("solid", start_color="FBEBD2")
    input_fill = PatternFill("solid", start_color="FFFF00")
    correct_fill = PatternFill("solid", start_color="C6EFCE", end_color="C6EFCE")
    correct_font = Font(name="Arial", size=11, color="006100")
    incorrect_fill = PatternFill("solid", start_color="FFC7CE", end_color="FFC7CE")
    incorrect_font = Font(name="Arial", size=11, color="9C0006")
    totals_font = Font(name="Arial", size=11, bold=True)
    totals_fill = PatternFill("solid", start_color="EEF1F6")
    legend_font = Font(name="Arial", size=10, italic=True)
    thin = Side(style="thin", color="D5DAE3")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    wrap_top = Alignment(wrap_text=True, vertical="top")

    workbook = Workbook()
    workbook.remove(workbook.active)

    for lang, sheet_name in config.languages.items():
        sheet = workbook.create_sheet(sheet_name)
        last_col = get_column_letter(label_col)
        script_font_name = config.script_fonts.get(lang)
        script_font = Font(name=script_font_name, size=12) if script_font_name else base_font
        script_col_indexes = {columns.index(name) + 1 for name in config.script_columns}
        log.info("sheet %s uses font %s for columns %s", sheet_name, script_font.name, list(config.script_columns))

        legend = ("Fill in only the yellow 'label' cells. Choose Correct if the translated answer "
                  "has the same meaning as the original answer (valid spelling variants count as "
                  "correct). Choose Incorrect if it is wrong, partly translated, or left untranslated. "
                  "Totals under each block update as you label.")
        sheet.append([legend])
        sheet.merge_cells(f"A1:{last_col}1")
        sheet["A1"].font = legend_font
        sheet["A1"].alignment = Alignment(wrap_text=True, vertical="center")
        sheet.row_dimensions[1].height = 45

        sheet.append(columns)
        for col_index in range(1, label_col + 1):
            cell = sheet.cell(row=2, column=col_index)
            cell.font = header_font
            cell.fill = header_fill
            cell.border = border
            cell.alignment = Alignment(vertical="center")

        validation = DataValidation(
            type="list",
            formula1='"' + ",".join(config.label_options) + '"',
            allow_blank=True,
            showErrorMessage=True,
            errorTitle="Invalid label",
            error="Choose Correct or Incorrect from the list.",
        )
        sheet.add_data_validation(validation)

        for file_name, label, direction, records in samples[lang]:
            row = sheet.max_row + 1
            sheet.cell(row=row, column=1, value=f"{label}  ({file_name}, {direction})")
            sheet.merge_cells(start_row=row, start_column=1, end_row=row, end_column=label_col)
            sheet.cell(row=row, column=1).font = block_font
            sheet.cell(row=row, column=1).fill = block_fill

            first_data_row = sheet.max_row + 1
            for record in records:
                values = [file_name] + [cell_text(record.get(key)) for key in config.json_columns] + [None]
                sheet.append(values)
                row = sheet.max_row
                for col_index in range(1, label_col + 1):
                    cell = sheet.cell(row=row, column=col_index)
                    cell.font = script_font if col_index in script_col_indexes else base_font
                    cell.border = border
                    cell.alignment = wrap_top
                label_cell = sheet.cell(row=row, column=label_col)
                label_cell.fill = input_fill
                validation.add(label_cell.coordinate)
            last_data_row = sheet.max_row

            label_range = f"{last_col}{first_data_row}:{last_col}{last_data_row}"
            sheet.conditional_formatting.add(
                label_range,
                CellIsRule(operator="equal", formula=['"Correct"'], fill=correct_fill, font=correct_font),
            )
            sheet.conditional_formatting.add(
                label_range,
                CellIsRule(operator="equal", formula=['"Incorrect"'], fill=incorrect_fill, font=incorrect_font),
            )

            for option in config.label_options:
                sheet.append([f"{label}: total {option}"])
                row = sheet.max_row
                sheet.merge_cells(start_row=row, start_column=1, end_row=row, end_column=label_col - 1)
                sheet.cell(row=row, column=1).alignment = Alignment(horizontal="right")
                total_cell = sheet.cell(
                    row=row,
                    column=label_col,
                    value=f'=COUNTIF({label_range},"{option}")',
                )
                for col_index in (1, label_col):
                    cell = sheet.cell(row=row, column=col_index)
                    cell.font = totals_font
                    cell.fill = totals_fill
                    cell.border = border
                total_cell.alignment = Alignment(horizontal="center")

        for col_index, name in enumerate(columns, start=1):
            sheet.column_dimensions[get_column_letter(col_index)].width = widths.get(name, 15)
        sheet.freeze_panes = "A3"
        log.info("sheet %s written with %d data rows", sheet_name,
                 sum(len(block[3]) for block in samples[lang]))

    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(config.output_path)
    log.info("saved workbook to %s", config.output_path.resolve())

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True,
                        help="Random seed. Required so the sample is always reproducible.")
    parser.add_argument("--output", type=Path, required=True, help="Path of the .xlsx file to write.")
    parser.add_argument("--input-dir", type=Path, default=Path("translated_benchmark_files"),
                        help="Folder holding the four translated .jsonl files.")
    parser.add_argument("--per-cell", type=int, default=15, help="Questions per language per file.")
    parser.add_argument("--dedup-across-files", action="store_true",
                        help="Skip a question id already drawn for the same language from an earlier file.")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".xlsx":
        parser.error("--output must end in .xlsx")
    return Config(
        input_dir=args.input_dir,
        output_path=args.output,
        seed=args.seed,
        per_cell=args.per_cell,
        dedup_across_files=args.dedup_across_files,
    )


def main():
    log = setup_logging()
    config = parse_args()
    log.info("config: %s", config)

    data_by_file = {}
    for file_name, _, _ in config.source_files:
        path = config.input_dir / file_name
        if not path.exists():
            raise FileNotFoundError(f"missing input file: {path}")
        records = read_jsonl(path, log)
        check_keys(records, path, config.json_columns)
        data_by_file[file_name] = records

    samples = draw_samples(config, data_by_file, log)
    write_workbook(config, samples, log)
    total = sum(len(block[3]) for blocks in samples.values() for block in blocks)
    log.info("finished: %d items across %d languages", total, len(samples))


if __name__ == "__main__":
    main()