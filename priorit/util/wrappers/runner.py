import sys
import importlib
import importlib.util
import argparse
import inspect
from pathlib import Path
import os
import logging

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python -m priorit.util.wrappers.runner <module_name_or_script_path> <function_name> [args...]", file=sys.stderr)
        sys.exit(1)

    target = sys.argv[1]
    function_name = sys.argv[2]
    remaining_args = sys.argv[3:]

    # Initialize the utility logger for background/worker logs
    log_level_str = os.environ.get("PRIORIT_LOG_LEVEL", "TRACE").upper()

    if "--log-level" in remaining_args:
        try:
            idx = remaining_args.index("--log-level")
            if idx + 1 < len(remaining_args):
                log_level_str = remaining_args[idx + 1].upper()
                remaining_args.pop(idx + 1)
                remaining_args.pop(idx)
        except ValueError:
            pass

    try:
        from priorit.util import logger as util_logger
        levels = {
            "TRACE": getattr(util_logger, "TRACE", 5),
            "DEBUG": logging.DEBUG,
            "INFO": logging.INFO,
            "WARNING": logging.WARNING,
            "ERROR": logging.ERROR,
            "CRITICAL": logging.CRITICAL
        }
        level = levels.get(log_level_str, getattr(util_logger, "TRACE", 5))
        util_logger.setup_logger(level)
    except Exception:
        pass

    # Import the module/script
    try:
        if target.endswith(".py") or "/" in target or "\\" in target:
            spec = importlib.util.spec_from_file_location("dynamic_module", target)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        else:
            module = importlib.import_module(target)
        
        func = getattr(module, function_name)
    except Exception as e:
        import traceback
        print(f"Error importing {function_name} from {target}: {e}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)

    # Un-decorate if wrapped
    func_to_inspect = func
    while hasattr(func_to_inspect, "__wrapped__"):
        func_to_inspect = getattr(func_to_inspect, "__wrapped__")

    # Create the dynamic parser
    parser = argparse.ArgumentParser(description=f"Auto-generated CLI for {function_name}")
    sig = inspect.signature(func_to_inspect)

    def make_converter(name, annotation, default_val):
        annotation_str = str(annotation)
        if "Path" in annotation_str or isinstance(default_val, Path):
            return lambda x: Path(x) if x is not None and x != "None" else None
        if "int" in annotation_str or (isinstance(default_val, int) and not isinstance(default_val, bool)):
            return lambda x: int(x) if x is not None and x != "None" else None
        if "float" in annotation_str or isinstance(default_val, float):
            return lambda x: float(x) if x is not None and x != "None" else None
        return lambda x: x if x is not None and x != "None" else None

    for name, param in sig.parameters.items():
        if name.startswith("_") or param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue

        default = param.default if param.default != inspect.Parameter.empty else None
        ptype = param.annotation if param.annotation != inspect.Parameter.empty else str
        is_bool = (ptype is bool) or isinstance(default, bool)

        if is_bool:
            def str_to_bool(val):
                if isinstance(val, bool):
                    return val
                if str(val).lower() in ("yes", "true", "t", "y", "1"):
                    return True
                return False
            parser.add_argument(f"--{name}", type=str_to_bool, nargs="?", const=True, default=default)
        else:
            converter = make_converter(name, ptype, default)
            parser.add_argument(f"--{name}", type=converter, default=default)

    parsed_args = parser.parse_args(remaining_args)
    
    func_to_inspect(**vars(parsed_args))
