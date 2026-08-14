import ast
from argparse import Namespace
from pathlib import Path


def parse_config(value: str) -> Namespace:
    expression = ast.parse(value, mode="eval").body
    if not (
        isinstance(expression, ast.Call)
        and isinstance(expression.func, ast.Name)
        and expression.func.id == "Namespace"
        and not expression.args
    ):
        raise ValueError("Config must be a Namespace(...) expression")
    values = {}
    for keyword in expression.keywords:
        if keyword.arg is None:
            raise ValueError("Config cannot contain **kwargs")
        values[keyword.arg] = ast.literal_eval(keyword.value)
    return Namespace(**values)


def load_config(model_path) -> Namespace:
    root = Path(model_path)
    config_path = root / "cfg_args"
    if config_path.is_file():
        return parse_config(config_path.read_text(encoding="utf-8"))
    return Namespace()


def write_config(model_path, args) -> None:
    root = Path(model_path)
    root.mkdir(parents=True, exist_ok=True)
    values = vars(args).copy()
    (root / "cfg_args").write_text(str(Namespace(**values)), encoding="utf-8")
