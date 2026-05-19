#Authors: Korbin Gillette & Kolton Reimann
#Competition: https://www.kaggle.com/competitions/child-mind-institute-problematic-internet-use/overview

import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
import datetime
from sklearn.metrics import cohen_kappa_score, make_scorer
from sklearn.pipeline import Pipeline
from sklearn.base import TransformerMixin, BaseEstimator 
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

def main():
	#open csv and load into dataframe
	cm_train = pd.read_csv('train.csv')
	cm_train = cm_train.drop(columns = ['id','PCIAT-Season', 'PCIAT-PCIAT_01', 'PCIAT-PCIAT_02',
	       'PCIAT-PCIAT_03', 'PCIAT-PCIAT_04', 'PCIAT-PCIAT_05', 'PCIAT-PCIAT_06',
	       'PCIAT-PCIAT_07', 'PCIAT-PCIAT_08', 'PCIAT-PCIAT_09', 'PCIAT-PCIAT_10',
	       'PCIAT-PCIAT_11', 'PCIAT-PCIAT_12', 'PCIAT-PCIAT_13', 'PCIAT-PCIAT_14',
	       'PCIAT-PCIAT_15', 'PCIAT-PCIAT_16', 'PCIAT-PCIAT_17', 'PCIAT-PCIAT_18',
	       'PCIAT-PCIAT_19', 'PCIAT-PCIAT_20', 'PCIAT-PCIAT_Total'])
	#make NaN target easy to parse
	cm_train['sii'] = cm_train['sii'].fillna(4)
	#map seasons to numbers
	def season2number(season):
	    if season == 'Winter':
	        return 1
	    elif season == 'Spring':
	        return 2
	    elif season == 'Summer':
	        return 3
	    elif season == 'Fall':
	        return 4
	    else:
	        return season
	for head in cm_train.columns:
	    cm_train[head] = cm_train[head].apply(season2number)
	#fill all NaN with 0
	cm_train = cm_train.fillna(0)
	#grab rows without NaN target
	good_row = np.where(cm_train[ 'sii' ] < 4)
	#store only rows with a good target in train set
	cm_train = cm_train.loc[good_row]
	#split train into x and y
	cm_train_xs = cm_train.drop(columns = ['sii'])
	cm_train_ys = cm_train['sii']

	#get test ready
	cm_test = pd.read_csv('test.csv')
	cm_test_id = cm_test['id']
	cm_test = cm_test.drop(columns = ['id'])
	#map seasons to numbers
	def season2number(season):
	    if season == 'Winter':
	        return 1
	    elif season == 'Spring':
	        return 2
	    elif season == 'Summer':
	        return 3
	    elif season == 'Fall':
	        return 4
	    else:
	        return season
	for head in cm_test.columns:
	    cm_test[head] = cm_test[head].apply(season2number)
	#fill all NaN with 0
	cm_test = cm_test.fillna(0)

	cm_steps = [
	        ( 'scale', StandardScaler() ),
	        ( 'feature', PCA(svd_solver = 'auto') ),
	        ( 'classify', GradientBoostingClassifier()),
	        ]
	cm_pipe = Pipeline(cm_steps)

	cm_grid = {
	    'feature__n_components': [
	            # 20,
	            # 21,
	            # 22,
	            # 23,
	            # 24,
	             25
	            # 26,
	            # 27,
	            # 28,
	            # 29,
	            #30,
	            # 31,
	            # 32,
	            #33,
	            # 34,
	            # 35,
	            # 0.1,
	            # 0.2,
	            # 0.3,
	            # 0.4,
	            # 0.5,
	            # 0.6,
	            # 0.7,
	            # 0.8,
	            # 0.9,
	            # 'mle',
	            # 0.99,
	            # 0.98,
	            # 0.97,
	            # 0.96,
	            # 0.95,
	            # 0.94,
	            # 0.93,
	            # 0.92,
	            # 0.91,
	            # 0.90,
	            # 0.89,
	            # 0.88,
	            # 0.87,
	            # 0.86,
	            # 0.85,
	    ],
	    'classify__learning_rate': [
	            # 0.01, 0.015, 0.02,
	            # 0.024, 0.03, 0.035,
	            # 0.04, 0.045,
	            # 0.05, 0.06, 0.07,
	            # 0.08, 0.09, 0.10,
	            # 0.11, 0.12, 0.13,
	            # 0.14, 0.15, 0.16,
	            # 0.17, 0.18, 0.19,
	            0.50#0.21, 0.22,
	            # 0.23, 0.24, 0.25,
	    ],
	    'classify__n_estimators': #range(780,820),
	    [ 199 ],
	    'classify__max_depth': #range(1,5),
	    [ 1,2 ],
	    'classify__max_features': [
	            'sqrt',
	            # 'log2',
	    ],
	}

	cm_metric_kappa = make_scorer(cohen_kappa_score, weights ='quadratic')
	# cm_search = RandomizedSearchCV(cm_pipe, cm_grid, n_iter=10, scoring = cm_metric_kappa, n_jobs = -1)
	cm_search = GridSearchCV(cm_pipe, cm_grid, scoring = cm_metric_kappa, n_jobs = -1, cv = 10)
	cm_search.fit(cm_train_xs,cm_train_ys)

	print(cm_search.best_score_)

	print(cm_search.best_params_)

	cm_predict = cm_search.predict(cm_test)

	#create csv output formatted like sample submission
	cm_product = {'id': cm_test_id, 'sii': cm_predict}
	cm_product = pd.DataFrame(cm_product)
	cm_product['sii'] = cm_product['sii'].astype(int)
	cm_product.to_csv('submission.csv', index=False);

	print(cm_product)

if __name__ == '__main__':
    main();
