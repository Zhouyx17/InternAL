cd AlphaEdit-main
python3 -m experiments.inject_only --alg_name=AlphaEdit  --model_name=/ssd/common/LLMs/Meta-Llama-3-8B-Instruct     --hparams_fname=Llama3-8B.json --ds_name=primekg2 --dataset_size_limit=10000    --num_edits=10000
