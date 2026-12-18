import numpy as np
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .physics import physics, FEATURES

class ModelSuite:
    def __init__(self,seed):
        self.seed=seed
        self.models={
            "random_forest":RandomForestRegressor(n_estimators=70,min_samples_leaf=3,n_jobs=1,random_state=seed),
            "boosting":HistGradientBoostingRegressor(max_iter=150,l2_regularization=1,random_state=seed),
            "neural_network":make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(48,32),max_iter=450,
                         early_stopping=True,random_state=seed)),
            "hybrid":HistGradientBoostingRegressor(max_iter=130,l2_regularization=2,random_state=seed)}
        self.q={}
    def fit(self,train,cal):
        x=train[FEATURES].to_numpy(); y=train.strength_mpa.to_numpy()
        for name,m in self.models.items():
            m.fit(x,y-physics(x) if name=="hybrid" else y)
        xc=cal[FEATURES].to_numpy(); yc=cal.strength_mpa.to_numpy()
        for name in self.names:
            err=np.sort(abs(yc-self.predict(name,xc)))
            rank=min(len(err),int(np.ceil((len(err)+1)*.90)))
            self.q[name]=float(err[rank-1])
        return self
    @property
    def names(self): return ["physics"]+list(self.models)
    def predict(self,name,x):
        x=np.atleast_2d(np.asarray(x,float))
        if name=="physics": return physics(x)
        p=self.models[name].predict(x)
        return p+physics(x) if name=="hybrid" else p
    def interval(self,name,x):
        p=self.predict(name,x); return p-self.q[name],p+self.q[name]
