cd /ssd/zhouyx/knowinject_new
base_path=./data
base_model='[MODEL_PATH]'
model_name='[MODEL_NAME]'
num_cuda=1
sampling_size=20
num_options=10
data_name=${model_name}_primekg_low_indirect_multi_${num_options}_samp_${sampling_size}_new_ref_single
data_nickname=RefInject
epochs=1
lr=3e-05

python train_sft_lora.py  --model ${base_model} --model_name ${model_name} --batch_size 8 --gradient_accumulation 1 --lr ${lr} --epochs ${epochs} --data_path ${data_name}
python evaluate_llama_primekg_probe_lora.py --model ${base_path}/${model_name}-${data_name}-full/${lr}/saved_model_${epochs}_epochs --model_name $model_name-${data_nickname}-${lr}lr-${epochs}ep --num_cuda $num_cuda --max_tokens 10
python evaluate_llama_other_benchmarks_lora.py --model ${base_path}/${model_name}-${data_name}-full/${lr}/saved_model_${epochs}_epochs --model_name $model_name-${data_nickname}-${lr}lr-${epochs}ep --num_cuda $num_cuda
