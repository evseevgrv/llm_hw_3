# ДЗ 3. Вызов инструментов с Qwen3.5-0.8B

Евсеев Григорий Владимирович, группа М05-604б.

Итоговая LoRA с рангом 16 и alpha 32 на всех линейных слоях после 313 шагов дала 237 точных ответов из 300 на dev (79,0%). Сравнение с базовой моделью и разбор пяти ошибок приведены в [отчете](report.md), измерения — в [таблице экспериментов](experiments.csv).

## Готовый адаптер

[Скачать адаптер из релиза v1.0.0](https://github.com/evseevgrv/llm_hw_3/releases/download/v1.0.0/hw3_adapter.zip). В архиве лежат `adapter_config.json` и `adapter_model.safetensors`. Чтобы получить готовые веса в каталоге `adapter/`, выполните из корня репозитория

```bash
curl -fL https://github.com/evseevgrv/llm_hw_3/releases/download/v1.0.0/hw3_adapter.zip -o hw3_adapter.zip
unzip hw3_adapter.zip
```

SHA-256 архива — `eaca6b74c0cc960e60beef3159bac81df9c94dec8e239b59be09144a5f1621cb`.

## Окружение и данные

Эксперименты выполнены на Tesla T4 в Google Colab с Python 3.13. Из корня проекта установите зависимости и скачайте файлы из репозитория курса. Если данные уже лежат в соседней папке `../data`, после установки зависимостей можно выполнить `ln -s ../data data` и пропустить загрузку.

```bash
python -m pip install -r requirements.txt
mkdir -p data
course=https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/6bd8165e1b533c07225363bdc9271e70e660ed25/homeworks/hw03_lora_tools
for split in train dev test_inputs; do
    curl -fL "$course/data/$split.jsonl" -o "data/$split.jsonl"
done
```

## Генерация и проверка

`--adapter` принимает путь к каталогу весов, идентификатор Hugging Face Hub или `none` для базовой модели. Команды используют жадную генерацию и записывают результаты заново. Точность можно посчитать только на dev, эталоны теста закрыты.

```bash
python predict.py --adapter adapter --input data/test_inputs.jsonl --output test_answers.jsonl
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
python predict.py --adapter adapter --input data/dev.jsonl --output dev_answers.jsonl
python score.py --pred dev_answers.jsonl --ref data/dev.jsonl --errors errors.jsonl
```

## Обучение

Для воспроизведения итоговой конфигурации достаточно одной команды. Чекпойнт после полной эпохи будет в `runs/lora16-all/step-313`. Его можно передать в `predict.py` через `--adapter runs/lora16-all/step-313`.

```bash
python train.py --variant lora16-all --data data
```

Для повторения всех экспериментов выполните следующую команду.

```bash
python experiments.py --data data
```

Скрипт оценивает zero-shot и three-shot, сравнивает четыре адаптера на шаге 78 и оценивает `lora16-all` на шаге 313. Он копирует лучший по dev адаптер в `adapter/`, обновляет `experiments.csv` и оба файла ответов на тест. Предсказания на dev и ошибки выбранной модели сохраняются в `runs/`. Для продолжения после разрыва сессии повторите команду с сохраненной папкой `runs/`. Завершенные варианты с актуальными весами будут использованы повторно.

Для запуска через [ноутбук Colab](colab.ipynb) скопируйте содержимое репозитория в `Мой диск/HW_3/solution/`, а три файла данных курса — в `Мой диск/HW_3/data/`. Откройте ноутбук в Colab, выберите T4 и выполните ячейки. Результаты всех экспериментов сохранятся на Google Диске.
