"""Compatibility entry point for the canonical part1/model.py implementation."""
from pathlib import Path as _ModelPath
import sys as _model_sys
_model_sys.dont_write_bytecode=True
import importlib.util as _model_import
_model_file=next(p for p in _ModelPath(__file__).resolve().parents if p.name=='codes')/'study2_model/version2/part1/model.py'
_model_name='study2_part1_model'
_study2_core=_model_sys.modules.get(_model_name)
if _study2_core is None or _ModelPath(_study2_core.__file__)!=_model_file:
    _model_spec=_model_import.spec_from_file_location(_model_name,_model_file)
    _study2_core=_model_import.module_from_spec(_model_spec);_model_sys.modules[_model_name]=_study2_core
    _model_spec.loader.exec_module(_study2_core)

globals().update({k:v for k,v in vars(_study2_core).items() if not k.startswith('_')})

def main():
    spec=_model_import.spec_from_file_location('study2_part1_parameters',_model_file.parent/'simulate.py')
    script=_model_import.module_from_spec(spec);_model_sys.modules[spec.name]=script;spec.loader.exec_module(script)
    print(script.validate_saved_results())
if __name__=='__main__':main()
