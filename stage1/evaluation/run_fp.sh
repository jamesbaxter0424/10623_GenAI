set -e
export NYC_DATA=~/genai-final/data/city
source ~/miniconda3/etc/profile.d/conda.sh
conda activate genai-final
cd ~/genai-final/evaluation
G=~/genai-final/generated
python c2st.py --oracle --collapse_all --name fp_oracle
python c2st.py --shuffle --collapse_all --name fp_shuffle_check
python c2st.py --pred_dir $G/globalmapper_nyc/prior --collapse_all --name fp_globalmapper_nyc_prior_test1000
python c2st.py --pred_dir $G/nyc_c3g3p0_test1000 --collapse_all --name fp_nyc_c3g3p0_test1000
python c2st.py --pred_dir $G/nyc_baseline_test1000_gtpos --collapse_all --name fp_nyc_baseline_test1000_gtpos
python c2st.py --pred_dir $G/nyc_c1_test1000 --collapse_all --name fp_nyc_c1_test1000
python c2st.py --pred_dir $G/nyc_c3_test1000 --collapse_all --name fp_nyc_c3_test1000
python c2st.py --pred_dir $G/citydreamer_nyc_test1000 --collapse_all --name fp_citydreamer_nyc_test1000
echo ALLDONE
