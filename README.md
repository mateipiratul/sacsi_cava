# Sistem Automat de Calcul al Scorului pentru Ingenious (SACSI)

## Cuvânt Înainte!

### Sumar

Obiectivul principal al acestui proiect este dezvoltarea unui sistem automat de calcul al scorului celor doi jucători ai unei partide de Ingenious, capabil de asemenea de a interpreta o anumită stare a jocului.

Arhitectura sistemului se pliază pe înșiruirea și interdependența sarcinilor, fiind modularizat astfel încât toată implementarea tehnică să conste în cinci module, ajungându-se la un total de opt module, împreună cu cele trei module ajutătoare.

### Condiții necesare

Presupun că orice versiune de Python `>= 3.10`, dată fiind preferința studentului de folosire a tipurilor `Either` (`cale_fisier: Path | str`) cu singurele librării externe utilizate fiind cele din `requirements.txt`:
```
numpy
opencv-python
```
Modulele standard utilizate sunt:
- `pathlib`
- `json`


## Structura proiectului

### Configurația de rulat

#### `main.py`: Punctul de intrare și configurare principal
Acesta este singurul fișier care trebuie modificat și rulat (`python3 main.py`) pentru a executa întregul flux, de la preprocesare până la generarea fișierelor `.txt`.

**Parametrii configurabili** sunt:
* `RAW_DIR`: Directorul cu datele inițiale, nemodificate; acesta trebuie să conțină două subdirectoare, cu numele `table-joc`, respectiv `table-scor` *(cu semnificațiile aferente)* **obligatoriu**.
* `RECT_DIR`: Analog `RAW_DIR`, dar aici sunt stocate imaginile preprocesate rezultate.
* `SUBMISSION_DIR`: Aici vor fi scrise fișierele `{game_id}_{move_id}.txt` și `{game_id}_mapare_table_scor.txt`
* `RUN_PREP`: Acesta este un flag care permite sau nu preprocesarea; **dacă fișierul este rulat pentru prima dată, să fie lăsat default True**
* `PREP_AUX`: Acesta este un flag care permite sau nu generarea de imagini auxiliare; **teoretic, acesta ar trebui lăsat False, dat fiind faptul că fișierele auxiliare preprocesate vor fi incluse în submisie**.


#### `path_config.py`

Modul scurt care stochează pur și simplu obiecte `Path` pentru ușurința utilizării și lizibilitatea codului.


### Module de orchestrare

#### `task_runner.py`
Orchestrează execuția secvențială a celor 4 sarcini (`run_pipeline`): apelează preprocesarea, încarcă grilele și măștile RDI, pre-indexează cele 200 de table de scor candidate (`preindex_candidate_scoreboards`), parcurge cele 20 de mutări ale fiecărui joc (`seq_game_proc`) și scrie fișierele `{game_id}_{move_id}.txt` și `{game_id}_mapare_table_scor.txt`.


#### `prep_imgs.py`
Wrapper peste clasa `BoardMaker` care automatizează preprocesarea imaginilor din directoarele `table-joc`, `table-scor` și a imaginilor auxiliare (`gen_proc_data`, `gen_train_data`, `gen_test_data`, `gen_aux_data`).


### Modulele pentru sarcini

#### Sarcina 0: `board_maker.py`

Preprocesare și generare a ambelor tipuri de table: de joc și de scor, prin clasa `BoardMaker`:
* Binarizarea (`_generate_threshold`): Convertește imaginea brută în spațiul `CIELAB` și aplică pragul adaptiv Otsu inversat pe canalul $b*$ _(axa albastru-galben)_.
* Extragerea și ordonarea vârfurilor (`_extract_board`, `_ord_pts`): Extrage conturul exterior de arie maximă, calculează înfășurătoarea convexă (`cv.convexHull`) și îl aproximează poligonal (`cv.approxPolyDP`, cu `epsilon=0.02` și caz marginal `cv.minAreaRect` dacă nu sunt extrase 4 vârfuri). Aceste vârfuri sunt ordonate în sensul acelor de ceasornic după unghiul polar față de centroid (`np.arctan2`) și rotite cu `np.roll` astfel încât prima valoare din rezultatul vector să fie colțul din stânga-sus; este aplicată ulterior prin intermediul acestor puncte o transformare `cv.warpPerspective`.

#### Sarcinile 1 & 2: `piece_identification.py`
Localizează piesa nou plasată și clasifică culorile segmentelor acesteia:
* Detecția poziției (`identify_new_pc_pos`, `_compute_best_score_pair`): Calculează diferența în spațiul `CIELAB` între cadrul anterior și cel curent și selectează perechea de celule adiacente (`1`–`85`) cu activarea medie însumată maximă.
* Clasificarea culorilor (`build_color_templates`, `identify_pc_colors`, `cell_to_mean_color`): Extrage media de culoare a șabloanelor `CIELAB` din celulele adnotate în imaginile auxiliare (filtrând pixelii peste `LUM_THRESH`) și asociază fiecărei celule ocupate culoarea cu distanța $L_1$ minimă.



#### Sarcinile 1, 2 & 4: `grid_maker.py`
Calibrează geometric grilele și construiește măștile booleene pentru regiunile de interes (RDI):
* Generare și caching JSON (`get_hexgrid_dict`, `get_scoregrid_dict`, `_get_dict`): Calculează coordonatele celor 91 de celule ale tablei de joc și ale grilei $19 \times 6$ de pe tabla de scor, salvându-le în `hexgrid_dict.json` și `grid_dict.json`.
* Măști RDI (`create_game_rois`, `create_score_rois`): Generează măști circulare pentru tabla de joc și măști dreptunghiulare pentru tabla de scor.



#### Sarcina 3: `game_logic.py`
Gestionează starea tablei și calculul punctajului pe mutare:
* `init_board_state`: Inițializează dicționarul tablei cu cele 6 colțuri imprimate și cele 85 de celule libere.
* `extract_score_from_gameboard`: Parcurge cele 6 direcții din `HEX_ADJ_TABLE` pentru fiecare segment al piesei noi, numără celulele consecutive de aceeași culoare și actualizează starea tablei.



#### Sarcina 4: `score_extraction.py`
Extrage scorul curent de pe o tablă de scor rectificată (`extract_score_from_scoreboard`): pentru fiecare dintre cele 6 coloane de culoare, evaluează croma medie pe cele 19 poziții și returnează indicele poziției cu saturație maximă.


### Modulele ajutătoare

#### `utils.py`

Acest modul conține *doar* funcții ajutătoare vizuale precum `show_image{s}()` și `load_img_lab()` pentru conversia ușoară a imaginilor în spațiul de culori `CIELAB`, cu o verificare de siguranță că imaginea chiar există. `compute_lab_diff()` este folosită pentru extragerea pieselor nou plasate și detecția pieselor de scor, deoarece operează pe ideea că piesele nou plasate vor lăsa un **impuls** de valoare mare în imagine, în comparație cu fundalul acesteia de luminozitate **scăzută**.

#### `constants.py`

O mulțime de constante care nu au neapărat nevoie de explicații suplimentare (precum `LUM_THRESH`, `RADIUS`, `SIZE_HEXAGON` și așa mai departe); valorile de incrementare ale tablei de joc sunt corelate cu modul în care ar funcționa geometria unei grile de hexagoane cu vârful în sus. De asemenea, conține tabela de adiacență direcțională a grilei hexagonale (`HEX_ADJ_TABLE`) și listele de celule adnotate manual pentru imaginile auxiliare.
