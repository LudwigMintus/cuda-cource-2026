# Lab 1. Векторные операции и активации

## Описание

Программа запускает три CUDA-ядра для векторов `float`. Для каждой пары `x`, `y` она считает сумму `x + y`, SAXPY `alpha * x + y` и ReLU `max(0, x)`. Результат SAXPY хранится отдельно от исходного `y`.

## Окружение

Проверки и замеры выполнены 13 декабря 2026 года на NVIDIA GeForce RTX 4060 Ti (16 ГиБ) в Linux x86_64 под WSL2. Драйвер Windows 610.88, CUDA Toolkit 12.8 (`nvcc` 12.8.93), GCC 13.3.0, CMake 3.28.3. Сборка Release для `sm_89` (`-DCMAKE_CUDA_ARCHITECTURES=89`), эталон NumPy 2.5.5.

## Компиляция

Команды выполняются из каталога лабораторной на машине с CUDA Toolkit.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target submission
```

Сборка использует C++17. Флаг `--fmad=false` оставляет в SAXPY два округления FP32, после умножения и после сложения, как в выражении NumPy. [Опции nvcc](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#fmad-true-false-fmad)

## Запуск

```bash
./build/submission --help
./build/submission --input data/example.txt --output build/coalesced.txt
./build/submission --input data/example.txt --output build/noncoalesced.txt --mode noncoalesced
```

В начале входного файла идут `N alpha`, затем `N` пар `x y`. Коэффициент `alpha` и значения в парах читаются как конечные числа FP32. Выход содержит три числа на строку в порядке «сумма, SAXPY, ReLU». При `N = 0` программа сообщает об ошибке и возвращает код `2`.

По умолчанию используется `coalesced` и 256 потоков в блоке. Для замеров размер блока задаётся при сборке через `-DLAB1_BLOCK_SIZE`.

## Реализация

`main.cpp` читает аргументы и входной файл, вызывает `RunOnGpu`, записывает ответы и печатает время. В `gpu.h` описаны вход, результат и сигнатура `RunOnGpu`. [Ввод и вывод](src/main.cpp) · [Заголовок](include/gpu.h)

В `gpu.cu` функция `cudaMalloc` выделяет один буфер с пятью участками по `N` чисел. В первых двух лежат `x` и `y`, в остальных — результаты трёх ядер. Функция `RunPass` копирует `x` и `y` на GPU, запускает ядра и копирует результаты обратно. В конце `cudaFree` освобождает буфер. [Код CUDA](src/gpu.cu)

В каждом ядре поток получает индекс `i`. `blockIdx.x` даёт номер блока, `threadIdx.x` — номер потока внутри блока, `blockDim.x` — размер блока, `gridDim.x` — число блоков.

| Режим | Индекс `i` | Шаг между соседними потоками блока |
| --- | --- | --- |
| `coalesced` | `blockIdx.x * blockDim.x + threadIdx.x` | 1 элемент |
| `noncoalesced` | `threadIdx.x * gridDim.x + blockIdx.x` | `gridDim.x` элементов |

При 2 блоках по 4 потока первый блок обработает индексы `0, 1, 2, 3` в `coalesced` и `0, 2, 4, 6` в `noncoalesced`. В обоих случаях пары «блок, поток» дают каждый индекс сетки ровно один раз. Число блоков округляется вверх, а ядра выполняют вычисления только при `i < N`. Запись по индексу `i` сохраняет порядок исходных пар.

## Проверка корректности

Скрипт сравнивает каждый столбец с выражением NumPy в FP32. Допуски `atol = 0` и `rtol = 0`, `+0` и `-0` равны. Скрипт печатает максимальную абсолютную ошибку каждого столбца. [Скрипт проверки](tests/check.py)

Ожидаемый результат для примера из задания.

```text
-1 0.5 0
-4 -4.5 1
4.5 2.5 4
```

На GPU тесты прошли для блоков из 128, 256 и 512 потоков. Максимальная абсолютная ошибка по всем трём столбцам во всех корректных тестах равна нулю.

| Вход | Режимы | Ожидалось | Результат на GPU |
| --- | --- | --- | --- |
| Пример, `N = 3` | Оба | Три строки выше | Совпало |
| Нулевая пара, `N = 1` | Оба | `0 0 0` | Совпало |
| Минимальные по модулю ненулевые FP32 с обоими знаками, `N = 2` | Оба | Совпадение с NumPy | Макс. ошибка `0` |
| Разные знаки и нули, `N = 255` | Оба | Совпадение с NumPy | Макс. ошибка `0` |
| Разные знаки и нули, `N = 256` | Оба | Совпадение с NumPy | Макс. ошибка `0` |
| Разные знаки и нули, `N = 257` | Оба | Совпадение с NumPy | Макс. ошибка `0` |
| Неполный последний блок, `N = 513` | Оба | Совпадение с NumPy | Макс. ошибка `0` |
| `N = 0` | По умолчанию | Код `2` | Код `2` |
| Заголовок с `N = 2147483647` без пар | По умолчанию | Код `2` | Код `2` |

## Результаты

Для массива из 4 194 304 пар сравниваются оба режима при 128, 256 и 512 потоках в блоке. После одного прогревочного прохода измеряются 10 проходов, медиана рассчитывается отдельно для каждого этапа.

`kernels_ms` измеряется событиями CUDA в стандартном потоке от первого до последнего ядра. Перед чтением времени программа ждёт завершающее событие. `h2d_ms`, `d2h_ms` и `total_ms` измеряются на CPU. После H2D программа ждёт окончания передачи через `cudaStreamSynchronize`, а обратное копирование завершается при возврате из `cudaMemcpy`. Полный цикл включает ожидания CPU. `allocation_ms` замеряется однократно при вызове `cudaMalloc` до прогрева. [Замеры CUDA](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#timing) · [Синхронизация копирований](https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html)

| Потоков в блоке | Режим | Аллокация, мс | H2D, мс | Три ядра, мс | D2H, мс | Полный цикл, мс |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | `coalesced` | 0.885 | 4.497 | 0.532 | 7.178 | 12.193 |
| 128 | `noncoalesced` | 0.925 | 4.495 | 1.240 | 7.093 | 12.815 |
| 256 | `coalesced` | 0.969 | 4.463 | 0.540 | 7.071 | 12.157 |
| 256 | `noncoalesced` | 0.924 | 4.532 | 1.280 | 7.007 | 12.978 |
| 512 | `coalesced` | 0.827 | 4.787 | 0.549 | 7.161 | 12.502 |
| 512 | `noncoalesced` | 0.908 | 4.523 | 1.283 | 7.352 | 13.414 |

## Выводы

В большом тесте начало каждого вектора выровнено на 32 байта, а размеры блоков кратны размеру варпа. При 256 потоках получается 16 384 блока. Соседние потоки варпа обращаются к `float` через 4 байта в `coalesced` и через 65 536 байт в `noncoalesced`. Один такой запрос варпа покрывает четыре 32-байтных сегмента в первом режиме и 32 сегмента во втором. На время также влияет кэш. При одном блоке обе формулы дают одинаковые адреса. [Коалесцирование в CUDA](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory)

`coalesced` ускорил три ядра в 2.33–2.37 раза, полный цикл — в 1.05–1.07 раза. При 256 потоках медианы H2D и D2H в сумме дают 11.53 мс при медиане полного цикла 12.16 мс. Самое низкое время ядер в этом прогоне получено с 128 потоками, самое низкое время полного цикла — с 256.

## Воспроизводимость

### Данные

Малый пример взят из задания. Скрипт генерирует проверочные массивы и большой вход из 4 194 304 пар с seed `42`, числами в диапазоне от `-8` до `8` и `alpha = -0.3`. Первая пара всегда нулевая. [Малый пример](data/example.txt)

### Полный запуск

Для повторения замеров на RTX 4060 Ti используется `cuda_arch=89`. Для другой карты укажите её compute capability без точки.

```bash
cuda_arch=89
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$cuda_arch"
cmake --build build --target submission
python3 -m venv build/venv
build/venv/bin/python -m pip install numpy
build/venv/bin/python tests/check.py

./build/submission --input data/example.txt --output build/small.txt
build/venv/bin/python tests/check.py --benchmark-input build/large.txt
for threads in 128 256 512; do
  bench_dir="build/bench-$threads"
  cmake -S . -B "$bench_dir" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="$cuda_arch" -DLAB1_BLOCK_SIZE="$threads"
  cmake --build "$bench_dir" --target submission
  build/venv/bin/python tests/check.py --binary "$bench_dir/submission"
  for mode in coalesced noncoalesced; do
    printf 'block=%s mode=%s\n' "$threads" "$mode"
    "$bench_dir/submission" --input build/large.txt --output build/large-result.txt --mode "$mode"
  done
done
```
