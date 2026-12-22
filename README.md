UCCBM Replication Code
Corresponding paper: A Multi-level Urban Cultural Consumption Behavior Model Integrating Organizational-Behavior Factors

How to Run

pip install numpy pandas scikit-learn matplotlib   # xgboost is optional; falls back automatically if missing
python uccbm.py           # full pipeline (place raw data in data/raw/ first)
Real Data Preparation (data/raw/ directory)
The original microdata are restricted by usage agreements and cannot be publicly distributed; please obtain them yourself:

CGSS 2017: Apply to the National Survey Research Center at Renmin University of China (http://cgss.ruc.edu.cn/), export as CSV, and name it cgss2017.csv;

WVS Wave 7 China: Download from the World Values Survey Association website (https://www.worldvaluessurvey.org/), and name it wvs7_china.csv.

Both files must contain the following columns (column names can be modified in CONSTRUCT_ITEMS at the top of uccbm.py):

Column	Meaning
urban	Urban/rural indicator (1 = urban)
city_code	Prefecture-level city administrative division code
gender, age, educ, ln_income, region	Harmonized common variables (Table 2)
a30_cinema, a30_read, a30_culture	CGSS A30 items 2, 4, 5 (Table 1 attitude item block)
wvs_q3_leisure, wvs_q5_autonomy	WVS Q3, Q5 (Table 1 intrinsic motivation item block)
proxy_*	Table 6 proxy item blocks (rename columns according to actual items in the codebook and update CONSTRUCT_ITEMS)
intention	Cultural consumption intention score (must be provided for real data)
behavior	Cultural consumption behavior score / annual participation frequency (must be provided for real data)
ABC, CFF	Actual behavioral control and contextual facilitating factor scores (must be provided for real data)
Outputs
results/table5_estimation_comparison.csv

results/fig3_fit.png ~ fig7_crosscity.png
