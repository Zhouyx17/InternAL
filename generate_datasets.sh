# Generate datasets for RefInject
python generate_refinject.py
# Generate datasets for InternAL
python elicit_internal_knowledge.py --model [MODEL_PATH] --model_name [MODEL_NAME]
python extract_internal_knowledge.py --model [MODEL_PATH] --model_name [MODEL_NAME]
python parsing_internal_knowledge.py --model_name [MODEL_NAME]
python generate_internal.py