1. Create a virtual environemnt and activate it
```shell
python3 -m venv .venv
source .venv/bin/activate
```

2. Install the project
```shell
pip install -r requirements/core.cpu.txt
```

3. Run the conversion file
```shell
python export_parseq_onnx.py
```


Then the converted graphs will be generated in ./parseq_onnx

For onnx usage, read the top docstrings in ./export_parseq_onnx.py
