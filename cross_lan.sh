# setup the environment
echo Setup the environment ...
set -e  # exit if error

# prepare folders
exp_path=exp
data_path=$exp_path/cross_data
res_path=$exp_path/cross_results
mkdir -p $exp_path $data_path $res_path

datasets="german russian chinese"

scoring_models="falcon-7b qwen3-4b"

base_models='PPL PPL_likelihood PPL_logrank PPL_lrr PPL_Fast' 

#evaluate divergence in the black-box setting
echo `date`, Evaluate models in the white-box setting:

# for N in $datasets_model; do
for D in $datasets; do
    for M in $scoring_models; do
        for BM in $base_models; do
            echo `date`, Evaluating on ${D}_${M}....
            python ./tda_score.py --reference_model_name ${M} --scoring_model_name ${M} --dataset $D --basemodel $BM \
                                    --dataset_file $data_path/${D}_${M} --output_file $res_path/${D}_${M}.${M}
        done
    done
done
# done