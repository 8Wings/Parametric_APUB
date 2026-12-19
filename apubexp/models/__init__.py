from .gaussian import Model

def get_model(name):
    if name=='gaussian_mixture': return Model()
    if name=='lognormal_mixture':
        from .lognormal import Model as LognormalModel
        return LognormalModel()
    raise ValueError(f'Unknown model {name}; register a module in apubexp/models/__init__.py')
