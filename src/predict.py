import pandas as pd
import pickle
import argparse
from tqdm import tqdm

from utils import segment_text_hybrid


def read_malformed_csv(filepath: str) -> pd.DataFrame:
    """
    Читает "сломанный" CSV, где разделитель - первая запятая,
    а последующие запятые являются частью текста.
    """
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        next(f)
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(',', 1)
            if len(parts) == 2:
                data.append(parts)

    df = pd.DataFrame(data, columns=['id', 'text_no_spaces'])
    df['id'] = pd.to_numeric(df['id'], errors='coerce')
    return df


def main(input_path: str, model_path: str, output_path: str):
    """
    Главная функция для генерации предсказаний.
    """
    print(f"1. Загрузка предобученной модели из '{model_path}'...")
    try:
        with open(model_path, 'rb') as f:
            model_components = pickle.load(f)
        print("Модель успешно загружена.")
    except FileNotFoundError:
        print(f"Ошибка: Файл модели не найден по пути '{model_path}'.")
        return

    print(f"2. Чтение данных для предсказания из '{input_path}'...")
    try:
        task_df = pd.read_csv(input_path, sep=';')
        if 'id' not in task_df.columns or 'text_no_spaces' not in task_df.columns:
            raise ValueError("Не найдены необходимые колонки.")
        print("Файл успешно прочитан как стандартный csv (sep=';')")
    except (pd.errors.ParserError, ValueError, KeyError):
        # если не удалась, используем парсер.
        print("Не удалось прочитать файл стандартным способом. Применяю парсер...")
        try:
            task_df = read_malformed_csv(input_path)
            print("Файл успешно прочитан с помощью парсера.")
        except Exception as e:
            print(f"Ошибка: Не удалось прочитать файл парсером: {e}")
            return
    except FileNotFoundError:
        print(f"Ошибка: Файл с данными не найден по пути '{input_path}'.")
        return

    print("3. Выполнение сегментации текстов...")
    predicted_positions_list = []
    for text in tqdm(task_df['text_no_spaces'], desc="Обработка"):
        _, predicted_positions = segment_text_hybrid(text, model_components)
        predicted_positions_list.append(str(predicted_positions))

    print("4. Формирование и сохранение submission файла...")
    submission_df = task_df[['id']].copy()
    submission_df['predicted_positions'] = predicted_positions_list

    submission_df.to_csv(output_path, index=False)
    print(f"Готово! Submission файл в '{output_path}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Скрипт для восстановления пробелов в тексте."
    )
    parser.add_argument(
        "--input_file",
        type=str,
        required=True,
        help="Путь к входному файлу с данными."
    )
    parser.add_argument(
        "--model_file",
        type=str,
        default="models/trigram_model.pkl",
        help="Путь к файлу с предобученной моделью."
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="submission.csv",
        help="Путь для сохранения файла с результатами."
    )

    args = parser.parse_args()

    main(
        input_path=args.input_file,
        model_path=args.model_file,
        output_path=args.output_file
    )
