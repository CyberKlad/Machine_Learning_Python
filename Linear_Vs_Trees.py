#Korbin Gillette Project1 Python CS437 lines vs trees
import pandas as pd
import numpy as np
import random
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline
from sklearn.base import TransformerMixin, BaseEstimator 
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import MinMaxScaler

def main():
    #open and store csv
    data = pd.read_csv('AmesHousing.csv');
    data = data.drop( columns = ['Neighborhood' ] )
    StrHead = ['MS Zoning', 'Exter Qual', 'Street', 'Alley', 'Lot Shape', 'Land Contour', 'Utilities', 'Lot Config',
               'Land Slope', 'Condition 1', 'Condition 2', 'Bldg Type', 'House Style',
               'Roof Style', 'Roof Matl', 'Exterior 1st', 'Exterior 2nd', 'Mas Vnr Type',
               'Exter Cond', 'Foundation', 'Bsmt Qual', 'Bsmt Cond', 'Bsmt Exposure', 'BsmtFin Type 1',
               'BsmtFin Type 2', 'Heating', 'Heating QC', 'Central Air', 'Electrical', 'Kitchen Qual',
               'Functional', 'Fireplace Qu', 'Garage Type', 'Garage Finish', 'Garage Qual', 'Garage Cond',
               'Paved Drive', 'Pool QC', 'Fence', 'Misc Feature', 'Sale Type', 'Sale Condition']
    for head in StrHead:
        data = pd.get_dummies(data, columns=[head],dtype=int)
    for head in data.columns:
        data[head] = data[head].fillna(0)
    data

    xs = data.drop( columns = [ 'SalePrice' ] )
    ys = data[ 'SalePrice' ]
    train_x, test_x, train_y, test_y = train_test_split( xs, ys, train_size = 0.7 )
    trainArray = []
    for label in train_x.columns:
        trainArray.append(label)
    trainArray.pop(0)
    trainArray.pop(0)

    #class provided by Professor Grant
    class SelectColumns( BaseEstimator, TransformerMixin ):
        def __init__( self, columns ):
            self.columns = columns
        def fit( self, xs, ys, **params ):
            return self
        # actually perform the selection
        def transform( self, xs ):
            xs[self.columns] = xs[self.columns].apply(lambda y: y) 
            return xs[ self.columns ]

    sample = int(np.sqrt(len(trainArray)))
    lineTestArray = []
    #making this 1 just so it doesnt take as long
    for i in range(1):
        lineTestArray.append(random.sample(trainArray, sample))
    treeTestArray = []
    for i in range(5):
        treeTestArray.append(random.sample(trainArray, len(trainArray)-1))

    lineSteps = [
            ( 'column_select', SelectColumns( ['Overall Qual'] )),
            ( 'scale', MinMaxScaler() ),
            ( 'target_regression', LinearRegression( n_jobs = -1 )),
            ]
    forestSteps = [
            ( 'column_select', SelectColumns( ['Overall Qual'] )),
            ( 'scale', MinMaxScaler() ),
            ( 'target_regression', RandomForestRegressor(n_jobs = -1 )),
        ]
    decisionSteps = [
            ( 'column_select', SelectColumns( ['Overall Qual'] )),
            ( 'scale', MinMaxScaler() ),
            ( 'target_regression', DecisionTreeRegressor()),
        ]
    gradientSteps = [
            ( 'column_select', SelectColumns( ['Overall Qual'] )),
            ( 'scale', MinMaxScaler() ),
            ( 'target_regression', GradientBoostingRegressor()),
        ]

    linePipe = Pipeline(lineSteps)
    forestPipe = Pipeline(forestSteps)
    decisionPipe = Pipeline(decisionSteps)
    gradientPipe = Pipeline(gradientSteps)

    lineGrid = {
    #grid has been commented to only allow one option for speed
            'column_select__columns': lineTestArray,
            'scale__feature_range':[
                (0,1),
                # (0,2),
                # (0,3),
                # (0,4),
                # (0,5),
            ],
            'target_regression': [
                LinearRegression( n_jobs = -1 ),
                # TransformedTargetRegressor(
                #     LinearRegression( n_jobs = -1 ),
                #     func = np.sqrt,
                #     inverse_func = np.square ),
                # TransformedTargetRegressor(
                #     LinearRegression( n_jobs = -1 ),
                #     func = np.cbrt,
                #     inverse_func = lambda y: np.power( y, 3 ) ),
                # TransformedTargetRegressor(
                #     LinearRegression( n_jobs = -1 ),
                #     func = np.log,
                #     inverse_func = np.exp),
            ],
        }
    forestGrid = {
    #grid has been commented to only allow one option for speed
            'column_select__columns': treeTestArray,
            'scale__feature_range':[
                (0,1),
                # (0,2),
                # (0,3),
                # (0,4),
                # (0,5),
            ],
            'target_regression__max_features': [
                #'sqrt',
                'log2',
            ],
            'target_regression__max_depth': #range(1,10),
            [
                5
            ], 
        }
    decisionGrid = {
    #grid has been commented to only allow one option for speed
            'column_select__columns': treeTestArray,
            'scale__feature_range':[
                (0,1),
                # (0,2),
                # (0,3),
                # (0,4),
                # (0,5),
            ],
            'target_regression__max_features': [
                #'sqrt',
                'log2',
            ],
            'target_regression__max_depth': #range(1,10),
            [
                7
            ], 
        }
    gradientGrid = {
    #grid has been commented to only allow one option for speed
            'column_select__columns': treeTestArray,
            'scale__feature_range':[
                # (0,1),
                # (0,2),
                # (0,3),
                # (0,4),
                (0,5),
            ],
            'target_regression__learning_rate': [
                # 0.05,
                # 0.06,
                0.07,
                0.08,
                # 0.09,
                # 0.10,
                # 0.11,
                # 0.12,
                # 0.13,
                # 0.14,
                # 0.15,
                # 0.16,
                # 0.17,
                # 0.18,
                # 0.19,
                # 0.20,
                # 0.21,
                # 0.22,
                # 0.23,
                # 0.24,
                # 0.25,
                # 0.26,
                # 0.27,
                # 0.28,
                # 0.29,
                # 0.30,
            ],
            'target_regression__n_estimators': [
                # 100,
                1000,
                # 10000,
            ],
            'target_regression__max_depth': #range(1,5),
            [
                5
            ],
            'target_regression__max_features': [
                'sqrt',
                # 'log2',
            ],
        }

    lineSearch = GridSearchCV(linePipe, lineGrid, scoring = 'r2', n_jobs = -1)
    lineSearch.fit(xs,ys)

    forestSearch = GridSearchCV(forestPipe, forestGrid, scoring = 'r2', n_jobs = -1)
    forestSearch.fit(xs,ys)

    decisionSearch = GridSearchCV(decisionPipe, decisionGrid, scoring = 'r2', n_jobs = -1)
    decisionSearch.fit(xs,ys)

    gradientSearch = GridSearchCV(gradientPipe, gradientGrid, scoring = 'r2', n_jobs = -1)
    gradientSearch.fit(xs,ys)

    print('Linear regression:')
    print(lineSearch.best_score_)
    print(lineSearch.best_params_)
    print()

    print('Random forest:')
    print(forestSearch.best_score_)
    print(forestSearch.best_params_)
    print()

    print('Decision tree:')
    print(decisionSearch.best_score_)
    print(decisionSearch.best_params_)
    print()

    print('Gradient boosting:')
    print(gradientSearch.best_score_)
    print(gradientSearch.best_params_)

if __name__ == '__main__':
    main();
