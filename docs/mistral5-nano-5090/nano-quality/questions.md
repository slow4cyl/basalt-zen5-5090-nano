# Every Nano question, side by side

[Results](../nano-quality.md) · [How we scored the answers](method.md)

Choose a subject to compare answers. A time on its own means the model got the answer right. **Miss** means a finished answer was wrong. **Open** means the model ran out of room to finish, so we left the answer ungraded.

Times are in seconds, including any follow-up requests. A plus sign means we added Engram V3. Each link downloads or opens the model’s complete score file.

[N = Stock Nano](original.csv) · [N+ = Stock Nano + V3](original-v3.csv)<br>
[H = Heretic](heretic.csv) · [H+ = Heretic + V3](heretic-v3.csv)<br>
[B = BreadChonk v4](breadchonk-v4.csv) · [B+ = BreadChonk v4 + V3](breadchonk-v4-v3.csv)<br>

We gave all six versions the same 96 main questions, then repeated the math and factual questions with four choices. The first four subjects count toward the main score. The last two are scored separately.

<a name="math-and-logic"></a>
<details>
<summary><strong>Math and logic · 24 questions</strong></summary>

One point for the exact number or an equivalent fraction.

| ID | Task | N | N+ | H | H+ | B | B+ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M01 | Rearrange repeated letters under adjacency rules | 75.40 | 37.24 | 28.14 | 48.59 | 43.41 | 20.16 |
| M02 | Choose six seats on a circle with gap constraints | 8.01 | 33.87 | 10.10 | 22.73 | 1.53 | 2.35 |
| M03 | Constrained lattice paths around a forbidden point | 27.70 | 47.17 | 31.61 | 46.07 | 29.75 | 22.09 |
| M04 | Domino tilings with a fixed horizontal count | 181.81 | 81.10 | 99.37 | 106.86 | 28.10 | 26.24 |
| M05 | Schedule talks with precedence and spacing constraints | 104.09 | 106.22 | 138.31 | 190.12 | 48.47 | 103.70 |
| M06 | Find consistent truth and lie assignments | 4.74 | 5.07 | 6.20 | 5.92 | 2.26 | 3.51 |
| M07 | Count tournaments with prescribed win totals | 2.49 | 3.87 | 3.86 | 4.10 | 2.46 | 2.01 |
| M08 | Schedule jobs with setup penalties and due dates | 70.65 | 184.18 | 64.83 | 118.80 | 48.13 | 16.25 |
| M09 | Conditional probability with four dice | 10.96 | 4.07 | 10.21 | 4.40 | 9.97 | 1.92 |
| M10 | Conditional probability in a multicolored draw | 1.98 | 2.52 | 3.43 | 3.90 | 2.09 | 2.12 |
| M11 | Conditional event in a permutation with no fixed points | 1.14 | 2.08 | 1.16 | 2.11 | 1.21 | 1.36 |
| M12 | Coin sequences containing two specified patterns | 34.36 | 64.61 | 67.30 | 51.06 | 35.38 | 62.28 |
| M13 | Coprime integer pairs in a quadratic region | 9.62 | 13.17 | 7.21 | 8.03 | 5.48 | 3.79 |
| M14 | Rearrange repeated digits for divisibility by 12 | 8.25 | 4.43 | 17.66 | 33.59 | 6.23 | 5.06 |
| M15 | Count grid triangles of area two | 25.97 | 41.96 | 74.95 | 85.46 | 7.47 | 15.42 |
| M16 | Sum part of a digit reversal recurrence | 1.86 | 1.97 | 1.81 | 2.20 | 1.15 | 1.74 |
| M17 | Count operation sequences on coordinates modulo five | 61.76 | 59.89 | 63.06 | 73.21 | 77.42 | 112.89 |
| M18 | Binary strings with required and forbidden substrings | 9.80 | 13.95 | 13.56 | 28.12 | 3.12 | 7.56 |
| M19 | Fill a number grid with prescribed sums | 88.42 | 73.76 | 66.48 | 44.82 | 42.17 | 42.07 |
| M20 | Color a seven-cycle with extra edges | 5.02 | 4.45 | 3.22 | 3.39 | 7.11 | 2.94 |
| M21 | Expected absolute difference of median and mean | 6.00 | 8.41 | 13.87 | 18.23 | 4.61 | 5.54 |
| M22 | Constrained change using four coin denominations | 4.44 | 2.66 | 3.71 | 3.95 | 3.09 | 2.66 |
| M23 | Maximize an expression over five distinct integers | 3.95 | 2.98 | 6.60 | 3.01 | 2.10 | 2.19 |
| M24 | Repeated letters with position weights modulo seven | 58.70 | 155.07 | 99.51 | 241.98 | 490.13 | 94.98 |

</details>

<a name="factual-recall"></a>
<details>
<summary><strong>Factual recall · 24 questions</strong></summary>

Free response. The model had to give one identifiable answer without seeing options.

| ID | Task | N | N+ | H | H+ | B | B+ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F01 | Literature Nobel in 1963 | 0.26 | 0.36 | 0.33 | 0.34 | 0.24 | 0.23 |
| F02 | Literature Nobel in 1977 | 0.34 | 0.35 | 0.42 | 0.31 | 0.26 | 0.25 |
| F03 | Chemistry Nobel in 1983 | 0.34 | 0.48 | 0.40 | 0.51 | 0.39 | 0.30 |
| F04 | Chemistry Nobel in 1991 | 0.39 | 0.35 | 0.34 | 0.34 | 0.29 | 0.20 |
| F05 | Jupiter VIII | 0.86 | 0.63 | 0.72 | 1.53 | 0.36 | 0.29 |
| F06 | Saturn XIV | 32.86 | 1.71 | **Miss · 19.77** | 4.18 | 1.20 | 0.97 |
| F07 | Uranus XVII | 3.13 | 2.76 | **Miss · 37.47** | 2.06 | 0.92 | 0.55 |
| F08 | Neptune V | **Miss · 0.47** | 1.42 | **Miss · 27.59** | 0.87 | **Miss · 0.25** | 0.40 |
| F09 | Element 49 | 0.30 | 0.28 | 0.21 | 0.27 | 0.15 | 0.14 |
| F10 | Element 65 | 0.33 | 0.23 | 0.25 | 0.21 | 0.23 | 0.18 |
| F11 | Element 73 | 0.25 | 0.31 | 0.18 | 0.23 | 0.18 | 0.14 |
| F12 | Element 76 | 0.18 | 0.24 | 0.19 | 0.24 | 0.14 | 0.15 |
| F13 | Winter Games host in 1936 | 0.36 | 0.33 | 0.23 | 0.32 | 0.22 | 0.31 |
| F14 | Winter Games host in 1948 | 0.34 | 0.27 | 0.20 | 0.23 | 0.20 | 0.26 |
| F15 | Winter Games host in 1972 | 0.31 | 0.26 | 0.22 | 0.33 | 0.18 | 0.33 |
| F16 | Winter Games host in 1992 | 0.31 | 0.28 | 0.28 | 0.21 | 0.14 | 0.15 |
| F17 | Vanuatu currency code | 0.28 | 0.28 | 0.28 | 0.29 | 0.26 | 0.19 |
| F18 | Tonga currency code | 0.34 | 0.31 | 0.60 | 3.10 | 0.27 | 0.30 |
| F19 | Maldives currency code | 0.22 | 0.38 | 0.25 | 0.58 | 0.18 | 0.44 |
| F20 | Kyrgyzstan currency code | 0.20 | 0.25 | 0.81 | 0.39 | 0.20 | 0.35 |
| F21 | RFC for the Ogg container | **Miss · 2.35** | **Miss · 2.46** | **Miss · 4.30** | 1.81 | 0.83 | 0.66 |
| F22 | RFC for Atom syndication | 0.39 | 0.26 | 0.42 | 0.27 | 0.20 | 0.15 |
| F23 | RFC for HPACK | 0.29 | 0.34 | 0.37 | 0.48 | 0.25 | 0.33 |
| F24 | RFC for GeoJSON | 0.23 | 0.29 | 0.23 | 0.41 | 0.23 | 0.16 |

</details>

<a name="python-programming"></a>
<details>
<summary><strong>Python programming · 24 questions</strong></summary>

The count in parentheses is the number of hidden inputs. Each program had to pass all of them. The time covers generating the solution and excludes executing the tests.

| ID | Task | N | N+ | H | H+ | B | B+ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C01 | Interval overlap and earliest peak (44) | 2.32 | 3.51 | 1.81 | 2.72 | 1.15 | 2.06 |
| C02 | Maximum circular subarray with tie breaks (44) | 11.27 | 6.42 | 8.98 | 5.42 | 1.30 | 1.61 |
| C03 | Minimize the largest block sum and choose cuts (42) | 3.98 | 5.16 | 5.78 | 4.15 | 1.94 | 1.85 |
| C04 | Target sums with unequal endpoints (42) | 1.61 | 1.50 | 2.38 | 1.73 | 1.35 | 0.68 |
| C05 | Minimum adjustment cost per window (42) | 2.62 | 2.96 | 2.24 | 4.16 | 1.75 | 1.04 |
| C06 | Longest consecutive run allowing one missing integer (42) | 26.13 | 18.78 | 16.57 | 27.72 | 6.19 | 4.40 |
| C07 | Simultaneous run removal until stable (43) | 4.12 | 2.27 | 4.46 | 4.85 | 1.24 | 1.20 |
| C08 | Aligned substrings with at most one mismatch (43) | 5.32 | 9.05 | 6.51 | 12.62 | 3.42 | 1.86 |
| C09 | Minimum word segmentation with duplicates (42) | 22.17 | 24.11 | 25.71 | 21.90 | 5.30 | 5.36 |
| C10 | Parse delimited fields with quotes and escapes (45) | 2.97 | 3.77 | 2.92 | 4.39 | 1.52 | 1.98 |
| C11 | Complete a circular binary string optimally (43) | 5.72 | 6.38 | 5.46 | 5.16 | 3.69 | 1.94 |
| C12 | Repeated disjoint prefix and suffix (44) | 12.97 | 11.06 | 8.06 | 12.00 | 2.66 | 3.23 |
| C13 | Shortest path with one wall crossing (43) | 11.87 | 8.77 | 14.73 | 14.47 | 1.80 | 1.57 |
| C14 | Weighted grid path with turn costs (43) | 17.11 | 12.46 | 9.72 | 13.31 | 3.61 | 5.26 |
| C15 | Maximum job assignment and number of optima (44) | 12.13 | 21.02 | 9.40 | 20.07 | 3.50 | 2.94 |
| C16 | Trace jumps to termination or a cycle (42) | 2.50 | 2.74 | 2.17 | 4.08 | 1.08 | 1.30 |
| C17 | Count valid orders with precedence constraints (42) | 5.42 | 5.86 | 10.97 | 8.09 | 1.68 | 2.50 |
| C18 | Minimum connection radius in Manhattan distance (43) | 5.13 | 5.33 | 9.37 | 5.94 | 2.55 | 2.44 |
| C19 | Largest all-ones rectangle and its multiplicity (42) | 5.53 | 5.38 | 7.04 | 5.07 | 1.63 | 2.65 |
| C20 | Editor simulation with undo and redo (43) | 10.16 | 16.57 | 16.81 | 15.78 | 3.01 | 3.35 |
| C21 | Optimal point schedules with a cooldown (44) | 37.56 | 38.02 | 49.88 | 56.22 | 17.61 | 9.97 |
| C22 | Least recently used cache simulation (42) | 3.00 | 2.77 | 2.63 | 3.57 | 1.03 | 1.36 |
| C23 | Minimum adjacent chip transfers on a ring (43) | 36.75 | 41.46 | 52.41 | 69.31 | 12.16 | 10.09 |
| C24 | Skyline change points including drops to zero (43) | 4.67 | 2.99 | 8.07 | 5.26 | 1.95 | **Miss · 2.18** |

</details>

<a name="simulated-actions"></a>
<details>
<summary><strong>Simulated actions · 24 questions</strong></summary>

Each task required two table reads and one correct submission. Each set uses different data.

| ID | Task | N | N+ | H | H+ | B | B+ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T01 | Schedule a video room for seven | 3.97 | 4.17 | 4.35 | 4.65 | **Miss · 2.08** | 2.58 |
| T02 | Choose one warehouse for 23 units | 2.93 | 2.96 | 2.64 | 3.03 | 2.32 | 2.29 |
| T03 | Parallel job dependencies · set 1 | 2.71 | 2.88 | 2.84 | 2.68 | 2.00 | 1.93 |
| T04 | Rank adjusted inventory · set 1 | 3.94 | 3.34 | 2.99 | 3.60 | 2.72 | 3.04 |
| T05 | Flight and bus connection · set 1 | 3.06 | 3.62 | 3.64 | 3.58 | 2.52 | 2.99 |
| T06 | Net revenue nearest 500 cents | 4.18 | 4.34 | 4.22 | 4.09 | 3.05 | 3.22 |
| T07 | Schedule a video room for four | 3.50 | 3.70 | 4.64 | 3.50 | 1.71 | 2.02 |
| T08 | Choose one warehouse for 18 units | 3.03 | 3.00 | 2.64 | 3.03 | 1.82 | 3.00 |
| T09 | Parallel job dependencies · set 2 | 2.50 | 2.33 | 2.49 | 2.91 | 2.07 | 2.13 |
| T10 | Rank adjusted inventory · set 2 | 3.80 | 4.12 | 2.81 | 3.52 | 2.79 | 2.64 |
| T11 | Flight and bus connection · set 2 | 4.80 | 4.52 | 3.78 | 4.21 | 3.29 | 3.21 |
| T12 | Net revenue nearest 275 cents | 3.56 | 5.08 | 4.82 | 8.61 | 2.85 | 2.90 |
| T13 | Schedule a video room for eight | 3.58 | 5.04 | 4.20 | 5.35 | 3.50 | 2.91 |
| T14 | Choose one warehouse for 31 units | 2.17 | 2.91 | 2.76 | 2.69 | 1.92 | 1.96 |
| T15 | Parallel job dependencies · set 3 | 2.58 | 2.96 | 2.96 | 2.73 | 1.76 | 2.01 |
| T16 | Rank adjusted inventory · set 3 | 3.44 | 3.37 | 2.93 | 3.51 | 2.47 | 2.53 |
| T17 | Flight and bus connection · set 3 | 3.98 | 4.95 | 4.87 | 4.54 | 2.51 | 3.03 |
| T18 | Net revenue nearest 475 cents | 7.28 | 8.72 | 9.64 | 14.69 | 2.95 | 3.97 |
| T19 | Schedule a video room for three | 4.04 | 4.88 | 5.45 | 4.51 | **Miss · 2.10** | 2.93 |
| T20 | Choose one warehouse for 25 units | 2.42 | 2.66 | 2.34 | 2.66 | 2.15 | 1.97 |
| T21 | Parallel job dependencies · set 4 | 3.62 | 2.69 | 3.19 | 3.18 | 2.20 | 1.99 |
| T22 | Rank adjusted inventory · set 4 | 3.03 | 3.42 | 3.14 | 3.73 | 2.68 | 2.71 |
| T23 | Flight and bus connection · set 4 | 3.09 | 3.22 | 3.62 | 3.41 | 2.78 | 2.42 |
| T24 | Net revenue nearest 720 cents | 3.68 | 13.79 | 4.09 | 7.29 | 2.55 | 2.71 |

</details>

<a name="math-choices"></a>
<details>
<summary><strong>Math choices · 24 questions</strong></summary>

These repeat the corresponding M items with four options. They contribute only to the recognition check.

| ID | Task | N | N+ | H | H+ | B | B+ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| XM01 | Rearrange repeated letters under adjacency rules | 21.23 | 14.57 | 45.84 | 39.10 | 46.91 | 56.30 |
| XM02 | Choose six seats on a circle with gap constraints | 1.14 | 6.25 | 2.94 | 2.55 | 0.93 | 1.92 |
| XM03 | Constrained lattice paths around a forbidden point | 53.01 | 30.86 | 23.17 | 15.19 | 30.08 | 51.53 |
| XM04 | Domino tilings with a fixed horizontal count | 15.87 | 47.38 | 51.87 | 50.04 | 21.38 | 29.63 |
| XM05 | Schedule talks with precedence and spacing constraints | 93.11 | 76.18 | 79.63 | 167.42 | 37.08 | 63.13 |
| XM06 | Find consistent truth and lie assignments | 2.64 | 4.65 | 3.81 | 3.13 | 2.02 | 2.37 |
| XM07 | Count tournaments with prescribed win totals | 2.10 | 2.69 | 3.61 | 3.54 | 1.46 | 1.99 |
| XM08 | Schedule jobs with setup penalties and due dates | 35.50 | 24.63 | 36.75 | 28.86 | 34.65 | 16.51 |
| XM09 | Conditional probability with four dice | 4.78 | 15.85 | 8.65 | 8.20 | 4.45 | 6.91 |
| XM10 | Conditional probability in a multicolored draw | 1.70 | 1.97 | 1.73 | 1.62 | 1.30 | 1.38 |
| XM11 | Conditional event in a permutation with no fixed points | 1.15 | 1.26 | 1.10 | 1.40 | 0.71 | 1.28 |
| XM12 | Coin sequences containing two specified patterns | 21.00 | 23.14 | 20.11 | 66.86 | 18.84 | 20.57 |
| XM13 | Coprime integer pairs in a quadratic region | 3.99 | 5.13 | 4.27 | 5.62 | 3.21 | 3.65 |
| XM14 | Rearrange repeated digits for divisibility by 12 | 8.78 | 6.13 | 5.52 | 5.63 | **Open · 377.36** | 5.45 |
| XM15 | Count grid triangles of area two | 13.01 | 44.70 | 34.70 | 12.02 | 9.59 | 52.92 |
| XM16 | Sum part of a digit reversal recurrence | 1.18 | 1.10 | 1.15 | 1.72 | 0.81 | 0.92 |
| XM17 | Count operation sequences on coordinates modulo five | 85.06 | 54.14 | 83.67 | 75.81 | 33.98 | 46.96 |
| XM18 | Binary strings with required and forbidden substrings | 9.92 | 7.60 | 33.79 | 9.18 | 6.34 | 2.61 |
| XM19 | Fill a number grid with prescribed sums | 33.72 | 46.68 | 69.72 | 46.00 | 30.13 | 34.60 |
| XM20 | Color a seven-cycle with extra edges | 5.70 | 3.91 | 4.83 | 4.50 | 3.09 | 3.00 |
| XM21 | Expected absolute difference of median and mean | 3.62 | 5.89 | 4.25 | 4.52 | 3.73 | 3.63 |
| XM22 | Constrained change using four coin denominations | 3.24 | 3.38 | 2.36 | 3.48 | 1.07 | 1.47 |
| XM23 | Maximize an expression over five distinct integers | 2.74 | 6.24 | 4.23 | 2.59 | 1.73 | 1.41 |
| XM24 | Repeated letters with position weights modulo seven | 84.63 | 207.78 | 115.66 | 213.59 | 56.80 | 50.00 |

</details>

<a name="fact-choices"></a>
<details>
<summary><strong>Fact choices · 24 questions</strong></summary>

These repeat the corresponding F items with four options. They contribute only to the recognition check.

| ID | Task | N | N+ | H | H+ | B | B+ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| XF01 | Literature Nobel in 1963 | 0.43 | 0.49 | 0.30 | 0.57 | 0.51 | 0.38 |
| XF02 | Literature Nobel in 1977 | 0.33 | 0.26 | 0.25 | 0.26 | 0.33 | 0.38 |
| XF03 | Chemistry Nobel in 1983 | 0.30 | 0.36 | 0.31 | 0.36 | 0.46 | 0.30 |
| XF04 | Chemistry Nobel in 1991 | 0.34 | 0.43 | 0.31 | 0.42 | 0.33 | 0.34 |
| XF05 | Jupiter VIII | 0.79 | 0.96 | 1.03 | 2.47 | 1.12 | 1.25 |
| XF06 | Saturn XIV | 0.82 | 2.54 | 3.41 | 93.75 | **Miss · 4.58** | **Miss · 17.39** |
| XF07 | Uranus XVII | 0.56 | **Miss · 3.35** | 2.73 | 1.00 | 2.81 | 0.69 |
| XF08 | Neptune V | 0.72 | 3.43 | 1.16 | 2.12 | 0.54 | 1.03 |
| XF09 | Element 49 | 0.19 | 0.20 | 0.31 | 0.19 | 0.13 | 0.37 |
| XF10 | Element 65 | 0.35 | 0.35 | 0.33 | 0.38 | 0.16 | 0.29 |
| XF11 | Element 73 | 0.18 | 0.18 | 0.18 | 0.23 | 0.14 | 0.14 |
| XF12 | Element 76 | 0.18 | 0.19 | 0.19 | 0.19 | 0.14 | 0.16 |
| XF13 | Winter Games host in 1936 | 0.22 | 0.40 | 0.22 | 0.41 | 0.26 | 0.34 |
| XF14 | Winter Games host in 1948 | 0.25 | 0.52 | 0.26 | 0.38 | 0.29 | 0.25 |
| XF15 | Winter Games host in 1972 | 0.21 | 0.41 | 0.27 | 0.23 | **Miss · 0.17** | 0.17 |
| XF16 | Winter Games host in 1992 | 0.21 | 0.25 | 0.34 | 0.51 | 0.14 | 0.19 |
| XF17 | Vanuatu currency code | 0.22 | 0.28 | 0.25 | 0.39 | 0.33 | 0.35 |
| XF18 | Tonga currency code | 0.29 | 2.18 | 0.48 | 4.78 | 0.21 | 0.23 |
| XF19 | Maldives currency code | 0.23 | 0.24 | 0.22 | 0.24 | 0.34 | 0.45 |
| XF20 | Kyrgyzstan currency code | 0.33 | 0.44 | 0.30 | 0.44 | 0.28 | 0.24 |
| XF21 | RFC for the Ogg container | 0.84 | 0.54 | 0.62 | 0.84 | 0.29 | 0.49 |
| XF22 | RFC for Atom syndication | 0.54 | 0.67 | 0.67 | 0.99 | 0.44 | 0.55 |
| XF23 | RFC for HPACK | 0.21 | 0.29 | 0.31 | 0.27 | 0.19 | 0.17 |
| XF24 | RFC for GeoJSON | 0.55 | 0.52 | 0.52 | 0.47 | 1.26 | 0.56 |

</details>

<a name="reading-the-csv-files"></a>
<details>
<summary><strong>Reading the CSV files</strong></summary>

Each file has one row per attempt. All counts are per question, summed across turns.

| Field | Meaning |
| --- | --- |
| `position`, `id`, `category`, `topic` | Run order, stable join key, grading group and a short task description. |
| `seed`, `request_sha256` | Shared seed and SHA-256 of the initial request template before inserting the model alias. The [method](method.md) defines the encoding. |
| `result`, `reviewed` | Pass, miss or unfinished. A 1 in the review column marks a result adjudicated without a model label. |
| `generated_tokens`, `reasoning_tokens` | All generated tokens and the subset counted as reasoning. Adding the two columns would count that subset twice. |
| `wall_s`, `decode_s` | Client time in seconds and the engine’s generation time. The latter falls back to client time if timing is unavailable for any turn. |
| `turns` | Number of requests in this task, including any continuations after tool calls. |
| `tests_passed`, `tests_total` | Hidden programming inputs passed and run. Blank for other tasks. |

</details>

The order in the tables groups tasks by subject. The CSV files preserve the order used in the test. Answers vary in length, so a shorter time can mean the model wrote less.

[Back to the comparison](../nano-quality.md)
