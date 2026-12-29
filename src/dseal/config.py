import os, yaml
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
CFG = yaml.safe_load(open(os.path.join(ROOT, 'config.yaml')))
def path(*p):
    return os.path.join(ROOT, *p)
