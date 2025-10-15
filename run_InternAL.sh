cd /ssd/zhouyx/knowinject_new
base_path=./data
base_model='[MODEL_PATH]'
model_name='[MODEL_NAME]'
num_cuda=1
sampling_size=20
num_options=10
num_choices=3
data_name=${model_name}_primekg_low_indirect_multi_${num_options}_samp_${sampling_size}-choices-${num_choices}_new_ref_inner
data_nickname=RefInject
epochs=1
lr=1e-05

python train_sft.py  --model ${base_model} --model_name ${model_name} --batch_size 8 --gradient_accumulation 1 --lr ${lr} --epochs ${epochs} --data_path ${data_name}
python evaluate_llama_primekg_probe.py --model ${base_path}/${model_name}-${data_name}-full/${lr}/saved_model_${epochs}_epochs --model_name $model_name-${data_nickname}-${lr}lr-${epochs}ep --num_cuda $num_cuda --max_tokens 10
python evaluate_llama_other_benchmarks.py --model ${base_path}/${model_name}-${data_name}-full/${lr}/saved_model_${epochs}_epochs --model_name $model_name-${data_nickname}-${lr}lr-${epochs}ep --num_cuda $num_cuda


ft_data_name=mmlu_sft
ft_data_nickname=mmlu-sft
ft_epochs=3
ft_lr=1e-05

python train_genft.py  --model ${base_path}/${model_name}-${data_name}-full/${lr}/saved_model_${epochs}_epochs --model_name $model_name-${data_nickname}-${lr}lr-${epochs}ep --batch_size 8 --gradient_accumulation 1 --lr ${ft_lr} --epochs ${ft_epochs} --data_path ${ft_data_name}
new_model_name=$model_name-${data_nickname}-${lr}lr-${epochs}ep
python evaluate_llama_primekg_probe.py --model ${base_path}/${new_model_name}-${ft_data_name}-full/${ft_lr}/saved_model_${ft_epochs}_epochs --model_name $new_model_name-${ft_data_nickname}-${ft_lr}lr-${ft_epochs}ep --num_cuda $num_cuda --max_tokens 10
python evaluate_llama_other_benchmarks.py --model ${base_path}/${new_model_name}-${ft_data_name}-full/${ft_lr}/saved_model_${ft_epochs}_epochs --model_name $new_model_name-${ft_data_nickname}-${ft_lr}lr-${ft_epochs}ep --num_cuda $num_cuda
