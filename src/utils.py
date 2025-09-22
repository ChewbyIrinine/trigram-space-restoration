import re
import math
from typing import List, Dict, Any, Tuple

# Константы алгоритма
MAX_WORD_LENGTH = 15  # Максимальная длина слова для перебора
START_TOKEN = "<s>"
TRIGRAM_BACKOFF_PENALTY = math.log(0.4)  # Штраф за откат с триграммы на биграмму
UNIGRAM_BACKOFF_PENALTY = math.log(0.4)  # Штраф за откат с биграммы на униграмму


def heuristic_pre_segment(text: str) -> List[str]:
    """
    Применяет эвристики для предварительного разделения "слипшегося" текста.
    """
    # отделяем знаки препинания пробелами
    text = re.sub(r'([,.?!])', r' \1 ', text)
    # разделяем последовательности букв и последовательности цифр
    text = re.sub(r'([a-zA-Zа-яА-ЯёЁ]+)([0-9]+)', r'\1 \2', text)
    text = re.sub(r'([0-9]+)([a-zA-Zа-яА-ЯёЁ]+)', r'\1 \2', text)
    # правило для смены регистра "wordUPPER" -> "word UPPER"
    text = re.sub(r'([a-zа-яё])([A-ZА-ЯЁ][a-zа-яё])', r'\1 \2', text)
    # убираем лишние пробелы и разделяем
    text = re.sub(r'\s+', ' ', text).strip()
    return text.split(' ')


def segment_chunk_trigram(text_chunk: str, model_components: Dict[str, Any]) -> List[str]:
    """
    Восстанавливает пробелы в одном сегменте текста с помощью триграммной модели с откатом.
    """
    text_chunk_lower = text_chunk.lower()
    n = len(text_chunk_lower)
    if n == 0:
        return []

    unigram_log_probs = model_components["unigram_log_probs"]
    bigram_log_probs = model_components["bigram_log_probs"]
    trigram_log_probs = model_components["trigram_log_probs"]
    oov_log_prob = math.log(1.0 / model_components["total_words"])

    costs = [-float('inf')] * (n + 1)
    costs[0] = 0

    # backpointers[i] хранит (j, prev_word_1, prev_word_2), где j - начало
    # последнего слова, а prev_word_1 и prev_word_2 - два слова, предшествующие ему
    backpointers = [None] * (n + 1)
    backpointers[0] = (0, START_TOKEN, START_TOKEN)

    for i in range(1, n + 1):
        for j in range(max(0, i - MAX_WORD_LENGTH), i):
            word = text_chunk_lower[j:i]

            if backpointers[j] is None:
                continue

            prev_cost = costs[j]
            # получение двух предыдущих слов для контекста
            _, prev_word_1, prev_word_2 = backpointers[j]

            # пробую найти триграмму
            log_p = trigram_log_probs.get((prev_word_1, prev_word_2, word))

            if log_p is None:
                # триграмма не найдена
                log_p_bigram = bigram_log_probs.get((prev_word_2, word))
                if log_p_bigram is not None:
                    log_p = log_p_bigram + TRIGRAM_BACKOFF_PENALTY
                else:
                    # биграмма не найдена
                    log_p_unigram = unigram_log_probs.get(word)
                    if log_p_unigram is not None:
                        log_p = log_p_unigram + UNIGRAM_BACKOFF_PENALTY
                    else:
                        # ничего не найдено
                        log_p = oov_log_prob - len(word) * math.log(10)

            current_total_cost = prev_cost + log_p

            if current_total_cost > costs[i]:
                costs[i] = current_total_cost
                original_case_word = text_chunk[j:i]
                # prev_word_2 становится prev_word_1, а текущее слово - новым prev_word_2
                backpointers[i] = (j, prev_word_2, original_case_word.lower())

    # восстановление последовательности слов
    words = []
    i = n
    while i > 0:
        j, _, _ = backpointers[i]
        words.append(text_chunk[j:i])
        i = j

    words.reverse()
    return words


def segment_text_hybrid(text_no_spaces: str, model_components: Dict[str, Any]) -> Tuple[str, List[int]]:
    """
    Основной пайплайн: применяет эвристики, затем функцию с триграммами.
    """
    # эвристическая пре-сегментация
    chunks = heuristic_pre_segment(text_no_spaces)

    all_words = []
    for chunk in chunks:
        # вызываем функцию с триграммами
        segmented_words = segment_chunk_trigram(chunk, model_components)
        all_words.extend(segmented_words)

    # сборка финального результата
    predicted_text_raw = " ".join(all_words)
    predicted_text_raw = re.sub(r' -(\S)', r' - \1', predicted_text_raw)
    predicted_text_raw = re.sub(r'(\S)- ', r'\1 - ', predicted_text_raw)
    predicted_text = re.sub(r'\s+([,.?!])', r'\1', predicted_text_raw)

    final_words = predicted_text.split(' ')
    predicted_positions = []
    current_pos = 0
    for word in final_words[:-1]:
        current_pos += len(word)
        predicted_positions.append(current_pos)

    return predicted_text, predicted_positions
