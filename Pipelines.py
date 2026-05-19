#Korbin Gillette Project1 Python CS437 Pipelines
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

def main():
    #open and store csv
    data = pd.read_csv('AmesHousing.csv');
    #list out all categorical features needing dummies
    StrHead = ['MS Zoning', 'Street', 'Alley', 'Lot Shape', 'Land Contour', 'Utilities', 'Lot Config',
           'Land Slope', 'Neighborhood', 'Condition 1', 'Condition 2', 'Bldg Type', 'House Style',
           'Roof Style', 'Roof Matl', 'Exterior 1st', 'Exterior 2nd', 'Mas Vnr Type', 'Exter Qual',
           'Exter Cond', 'Foundation', 'Bsmt Qual', 'Bsmt Cond', 'Bsmt Exposure', 'BsmtFin Type 1',
           'BsmtFin Type 2', 'Heating', 'Heating QC', 'Central Air', 'Electrical', 'Kitchen Qual',
           'Functional', 'Fireplace Qu', 'Garage Type', 'Garage Finish', 'Garage Qual', 'Garage Cond',
           'Paved Drive', 'Pool QC', 'Fence', 'Misc Feature', 'Sale Type', 'Sale Condition']
    for head in StrHead:
        data = pd.get_dummies(data, columns=[head],dtype=bool)
    for head in data.columns:
        data[head] = data[head].fillna(0)

    #create x y split
    xs = data.drop(columns = ['SalePrice']);
    ys = data['SalePrice'];
    #set up an array with all of the names of features I might look at
    trainArray = []
    for label in xs.columns:
        trainArray.append(label)
    trainArray.pop(0)
    trainArray.pop(0)

    #create pipeline step
    class SelectColumns( BaseEstimator, TransformerMixin ):
        def __init__( self, columns ):
            self.columns = columns;
        def fit( self, xs, ys, **params ):
            return self;
        # actually perform the selection
        def transform( self, xs ):
            return xs[ self.columns ];

    #define steps
    steps = [
            ( 'column_select', SelectColumns( ['Overall Qual'] )),
            ( 'target_regression', LinearRegression( n_jobs = -1 )),
            ]

    #convert steps into a pipeline
    pipe = Pipeline(steps);
    #this was used to find a good set of features
    sample = len(trainArray)-30


    #create grid
    grid = { 
        'column_select__columns':[
            #below comments was my attempt to find a feature set randomly with good r2 value
            # random.sample(trainArray, sample),
            # random.sample(trainArray, sample),
            # random.sample(trainArray, sample),
            # random.sample(trainArray, sample),
            # random.sample(trainArray, sample),

            #this was a feature set that had good r2 value fromtesting random.sample about .86
            #and technically performs better then the ones below but would sometimes error out 
            #saying some numbers in crosss validation were infinite
            # ['Roof Style_Gambrel', 'BsmtFin Type 1_GLQ', 'Heating QC_Ex', 'BsmtFin Type 2_LwQ',
            #  'Exterior 1st_AsbShng', 'Neighborhood_Blmngtn', 'Garage Cond_Ex', 'Lot Shape_IR3',
            #  'Land Slope_Sev', 'Sale Type_ConLI', 'Bedroom AbvGr', 'Misc Feature_Gar2',
            #  'Sale Condition_Alloca', 'Condition 1_RRNe', 'Neighborhood_SawyerW',
            #  'Bldg Type_1Fam', 'Utilities_NoSewr', 'Lot Shape_Reg', 'Exterior 2nd_CmentBd',
            #  'Condition 1_PosN', 'Bsmt Full Bath', 'Exterior 2nd_HdBoard', 'Exterior 1st_HdBoard',
            #  'Foundation_Wood', 'Land Contour_HLS', 'Exterior 2nd_Stucco', 'Garage Cars',
            #  'Functional_Mod', 'MS Zoning_I (all)', 'Condition 1_Artery', 'Condition 1_Feedr',
            #  'Garage Finish_RFn', 'Total Bsmt SF', 'Exter Qual_Fa', 'Kitchen Qual_Fa',
            #  'Exterior 2nd_VinylSd', 'Lot Frontage', 'Exterior 1st_Stucco', 'House Style_1.5Fin',
            #  'Wood Deck SF', 'Exterior 2nd_Stone', 'Condition 1_Norm', 'Exterior 2nd_ImStucc',
            #  'Street_Pave', 'Exter Cond_Ex', 'Electrical_SBrkr', 'BsmtFin Type 1_LwQ',
            #  'Neighborhood_BrDale', 'Exter Cond_Gd', 'Heating QC_TA', 'Functional_Min1',
            #  'Garage Finish_Unf', 'Exterior 1st_Plywood', 'Lot Shape_IR2', 'Condition 1_RRAn',
            #  'Sale Type_ConLw', 'Garage Qual_Fa', 'Functional_Min2', 'Neighborhood_OldTown',
            #  'BsmtFin Type 2_Unf', 'Foundation_Slab', 'Garage Type_BuiltIn', 'Bsmt Qual_Ex',
            #  'Sale Type_Con', 'Year Built', 'Fireplace Qu_TA', 'Neighborhood_BrkSide',
            #  'MS SubClass', 'Neighborhood_Sawyer', 'Pool QC_Ex', 'Kitchen Qual_TA', 'Year Remod/Add',
            #  'Garage Cond_Po', 'BsmtFin SF 1', 'Garage Cond_Gd', 'Land Slope_Gtl', 'Central Air_Y',
            #  'Electrical_FuseF', 'Exterior 2nd_AsbShng', 'Neighborhood_Mitchel',
            #  'Sale Condition_Abnorml', 'Garage Qual_Po', 'Mas Vnr Type_CBlock', 'Bldg Type_Duplex',
            #  'Neighborhood_Gilbert', 'Neighborhood_StoneBr', 'Roof Matl_Membran', 'Bsmt Cond_Po',
            #  'Sale Type_COD', 'Exter Cond_TA', 'Functional_Sal', 'Alley_Grvl', 'Exter Qual_Ex',
            #  'Exterior 1st_CemntBd', 'Bsmt Exposure_Mn', 'Garage Type_2Types', 'BsmtFin Type 1_ALQ',
            #  'Exter Cond_Fa', 'Exterior 1st_VinylSd', 'Misc Feature_Elev', 'Condition 2_RRAn',
            #  'Heating_Floor', 'BsmtFin Type 1_Unf', 'Garage Type_Detchd', 'House Style_2Story',
            #  'Garage Type_Basment', 'MS Zoning_RH', 'Screen Porch', 'Neighborhood_NAmes',
            #  'Exterior 2nd_PreCast', 'Central Air_N', 'Land Contour_Low', 'Garage Cond_Fa',
            #  'Exterior 2nd_CBlock', 'Sale Condition_Partial', 'Exterior 1st_PreCast',
            #  'Misc Feature_Shed', 'Garage Cond_TA', 'Fence_MnPrv', 'Roof Matl_Tar&Grv',
            #  'Bsmt Qual_Po', 'Bsmt Cond_Fa', 'Roof Style_Flat', 'House Style_SLvl',
            #  'Mas Vnr Type_BrkFace', 'Mas Vnr Area', 'Misc Feature_Othr', 'Neighborhood_MeadowV',
            #  'Fireplace Qu_Gd', 'Neighborhood_Edwards', 'Lot Config_Inside', 'Fireplace Qu_Fa',
            #  'Enclosed Porch', 'Low Qual Fin SF', 'Sale Type_Oth', 'Bsmt Qual_Fa', 'BsmtFin Type 2_Rec',
            #  'Foundation_PConc', 'BsmtFin Type 1_BLQ', 'Condition 2_Artery', 'Exterior 1st_BrkFace',
            #  'Exter Cond_Po', 'Garage Qual_Gd', 'TotRms AbvGrd', 'Sale Type_New', 'Functional_Maj2',
            #  'Neighborhood_GrnHill', 'Kitchen Qual_Ex', 'House Style_SFoyer', 'Functional_Maj1',
            #  'Heating QC_Fa', 'Electrical_FuseP', 'Land Contour_Lvl', 'Neighborhood_Landmrk',
            #  'Heating QC_Gd', 'Neighborhood_SWISU', 'Bldg Type_TwnhsE', 'Utilities_NoSeWa',
            #  'MS Zoning_RL', 'Sale Condition_AdjLand', 'Neighborhood_IDOTRR', 'Exterior 1st_Wd Sdng',
            #  'Kitchen Qual_Po', 'Exterior 1st_MetalSd', 'Neighborhood_ClearCr', 'Paved Drive_Y',
            #  'Neighborhood_Somerst', 'Bsmt Half Bath', 'Exterior 2nd_Wd Shng', 'Lot Shape_IR1',
            #  'Heating_Wall', 'Exterior 1st_CBlock', 'Roof Matl_Roll', 'Neighborhood_NridgHt',
            #  'Bsmt Cond_Ex', '1st Flr SF', 'Exterior 2nd_Brk Cmn', 'Heating QC_Po', 'MS Zoning_FV',
            #  'Garage Qual_Ex', 'Exterior 1st_BrkComm', 'Exterior 2nd_Other', 'Condition 2_PosA',
            #  'Garage Type_Attchd', 'Overall Cond', 'Exterior 1st_WdShing', 'Bldg Type_2fmCon',
            #  'Neighborhood_NPkVill', 'Pool QC_Fa', 'Neighborhood_Timber', 'Neighborhood_NoRidge',
            #  'Bsmt Unf SF', 'Lot Area', 'Open Porch SF', 'Garage Yr Blt', 'Neighborhood_Blueste',
            #  'Mas Vnr Type_Stone', 'Electrical_Mix', 'Condition 2_PosN', 'BsmtFin Type 2_GLQ',
            #  'Condition 1_PosA', 'Roof Style_Gable', 'Roof Matl_ClyTile', 'Bsmt Exposure_No',
            #  'Paved Drive_N', 'Heating_GasW', 'Condition 1_RRNn', 'Roof Style_Mansard', 'Alley_Pave',
            #  'House Style_2.5Unf', 'Roof Matl_CompShg', 'Roof Matl_WdShngl', 'Condition 2_RRNn',
            #  'Bsmt Cond_Gd', 'Exterior 1st_Stone', 'Lot Config_FR3', 'Fireplaces', 'Land Slope_Mod',
            #  'Exter Qual_Gd', 'Pool QC_Gd', 'Bsmt Qual_TA', 'Gr Liv Area', 'Exterior 2nd_AsphShn',
            #  'Neighborhood_Crawfor', 'Mo Sold', 'Functional_Typ', 'BsmtFin Type 2_BLQ',
            #  'Sale Condition_Normal', 'Electrical_FuseA', 'Lot Config_FR2', 'House Style_1Story',
            #  'Garage Qual_TA', 'Sale Condition_Family', 'Roof Style_Shed', 'Lot Config_CulDSac',
            #  'Neighborhood_Greens', 'Exterior 2nd_BrkFace', 'Neighborhood_Veenker',
            #  'Exterior 2nd_MetalSd', 'Yr Sold', 'Garage Area', 'Lot Config_Corner',
            #  'Neighborhood_CollgCr', 'House Style_1.5Unf', '2nd Flr SF', 'Utilities_AllPub',
            #  'Overall Qual', 'Mas Vnr Type_BrkCmn', 'Street_Grvl', 'Half Bath', 'Fireplace Qu_Po',
            #  'Condition 1_RRAe', 'Fence_GdPrv'],

            #these were more currated sets
            #array with columns that seem important
            ['Overall Qual', 'Gr Liv Area', 'Garage Cars', 'Garage Area', 'Total Bsmt SF', '1st Flr SF',
            'Year Built', 'Full Bath', 'Year Remod/Add', 'Mas Vnr Area', 'TotRms AbvGrd', 'Full Bath', 'Half Bath',
            'Bedroom AbvGr', 'Kitchen AbvGr', 'TotRms AbvGrd', 'Exter Qual_Ex', 'Exter Qual_Fa', 'Exter Qual_Gd',
            'Exter Qual_TA', 'Exter Cond_Ex', 'Exter Cond_Fa', 'Exter Cond_Gd', 'Exter Cond_Po', 'Exter Cond_TA',
            'Neighborhood_Blmngtn', 'Neighborhood_Blueste', 'Neighborhood_BrDale', 'Kitchen Qual_Ex', 
            'Kitchen Qual_Fa', 'Kitchen Qual_Gd', 'Kitchen Qual_Po', 'Kitchen Qual_TA', 
            'Neighborhood_BrkSide', 'Neighborhood_ClearCr', 'Neighborhood_CollgCr', 'Neighborhood_Crawfor', 
            'Neighborhood_Edwards', 'Neighborhood_Gilbert', 'Neighborhood_Greens', 'Neighborhood_GrnHill', 
            'Neighborhood_IDOTRR', 'Neighborhood_Landmrk', 'Neighborhood_MeadowV', 'Neighborhood_Mitchel',
            'Neighborhood_NAmes', 'Neighborhood_NPkVill', 'Neighborhood_NWAmes', 'Neighborhood_NoRidge',
            'Neighborhood_NridgHt', 'Neighborhood_OldTown', 'Neighborhood_SWISU', 'Neighborhood_Sawyer',
            'Neighborhood_SawyerW', 'Neighborhood_Somerst', 'Neighborhood_StoneBr', 'Neighborhood_Timber',
            'Neighborhood_Veenker'],

            #array with columns that seem important minus neighborhoods
            # ['Overall Qual', 'Gr Liv Area', 'Garage Cars', 'Garage Area', 'Total Bsmt SF', '1st Flr SF',
            # 'Year Built', 'Full Bath', 'Year Remod/Add', 'Mas Vnr Area', 'TotRms AbvGrd', 'Full Bath', 'Half Bath',
            # 'Bedroom AbvGr', 'Kitchen AbvGr', 'TotRms AbvGrd', 'Exter Qual_Ex', 'Exter Qual_Fa', 'Exter Qual_Gd',
            # 'Exter Qual_TA', 'Exter Cond_Ex', 'Exter Cond_Fa', 'Exter Cond_Gd', 'Exter Cond_Po', 'Exter Cond_TA',
            # 'Kitchen Qual_Ex', 'Kitchen Qual_Fa', 'Kitchen Qual_Gd', 'Kitchen Qual_Po', 'Kitchen Qual_TA', 
            # ],


            # #array with columns that seem important minus neighborhoods and Kitchen Qual
            # ['Overall Qual', 'Gr Liv Area', 'Garage Cars', 'Garage Area', 'Total Bsmt SF', '1st Flr SF',
            # 'Year Built', 'Full Bath', 'Year Remod/Add', 'Mas Vnr Area', 'TotRms AbvGrd', 'Full Bath', 'Half Bath',
            # 'Bedroom AbvGr', 'Kitchen AbvGr', 'TotRms AbvGrd', 'Exter Qual_Ex', 'Exter Qual_Fa', 'Exter Qual_Gd',
            # 'Exter Qual_TA', 'Exter Cond_Ex', 'Exter Cond_Fa', 'Exter Cond_Gd', 'Exter Cond_Po', 'Exter Cond_TA',
            # ],

            # #array with columns that seem important minus neighborhoods, Kitchen qual and exter qual
            # ['Overall Qual', 'Gr Liv Area', 'Garage Cars', 'Garage Area', 'Total Bsmt SF', '1st Flr SF',
            # 'Year Built', 'Full Bath', 'Year Remod/Add', 'Mas Vnr Area', 'TotRms AbvGrd', 'Full Bath', 'Half Bath',
            # 'Bedroom AbvGr', 'Kitchen AbvGr', 'TotRms AbvGrd',],


            
        ],
        'target_regression': [
            LinearRegression( n_jobs = -1 ),
            TransformedTargetRegressor(
                LinearRegression( n_jobs = -1 ),
                func = np.sqrt,
                inverse_func = np.square ),
            TransformedTargetRegressor(
                LinearRegression( n_jobs = -1 ),
                func = np.cbrt,
                inverse_func = lambda y: np.power( y, 3 ) ),
            TransformedTargetRegressor(
                LinearRegression( n_jobs = -1 ),
                func = np.log,
                inverse_func = np.exp),
        ],
    }

    search = GridSearchCV(pipe, grid, scoring = 'r2', n_jobs = -1);
    #use xs and ys to fit since GridSearchCV creates its own train test set per assingment
    search.fit(xs,ys);
    print(search.best_score_);
    print(search.best_params_);

if __name__=="__main__":
    main();
