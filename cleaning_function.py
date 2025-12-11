#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 26 14:34:26 2025

@author: romansemenko
"""

def judgment_calls(df, select_first_visit = True,
                   replace_nan_and_q_mark_w_na = True,
                   col_na_percent_to_remove = 0.3, 
                   change__resp_to_0_1 = True, 
                   impute_any_NA = False,
                   convert_char_to_categ = True):
    



    import pandas as pd
    import numpy as np


    # select only first visit:     
    if select_first_visit:
        df = df.loc[df.groupby("patient_nbr")["encounter_id"].idxmin()].reset_index(drop=True)
    
    
    # replace ? with NA
    if replace_nan_and_q_mark_w_na:
        df = df.replace(["?", np.nan], pd.NA)
    
    # remove column with more than col_na_percent_to_remove NAs
    if col_na_percent_to_remove:
        df = df.loc[:, df.isna().mean() < col_na_percent_to_remove]    
    
    #response as 0 and 1
    if change__resp_to_0_1: 
        df["readmitted"] = df["readmitted"].map({"<30": 1}).fillna(0).astype(int)
    
    #placeholder for impute_any_NA
    if impute_any_NA:
        print('temporarely holder: implement impute NA part of the cleaning function')
    
    # convert string (char) to categorical
    if convert_char_to_categ:
        df = df.astype({col: "category" for col in df.select_dtypes(include="object").columns})
    
    return df


def map_icd9_to_group(code):
    
    import pandas as pd
    import numpy as np
    
    
    if pd.isna(code):
        return 'Unknown'
    
    # Remove any leading/trailing spaces
    code = str(code).strip()
    
    # Handle E–V codes separately (codes starting with E or V)
    if code.startswith(('E', 'V')):
        return 'External'
    
    # Remove decimal part if present (e.g., '250.01' -> '250')
    code_main = code.split('.')[0]
    
    # Convert to int if possible
    try:
        code_int = int(code_main)
    except:
        return 'Other'
    
    # Map ranges to groups
    if 390 <= code_int <= 459 or code_int == 785:
        return 'Circulatory'
    elif 460 <= code_int <= 519 or code_int == 786:
        return 'Respiratory'
    elif 520 <= code_int <= 579 or code_int == 787:
        return 'Digestive'
    elif code_int == 250:
        return 'Diabetes'
    elif 800 <= code_int <= 999:
        return 'Injury'
    elif 710 <= code_int <= 739:
        return 'Musculoskeletal'
    elif 580 <= code_int <= 629 or code_int == 788:
        return 'Genitourinary'
    elif 140 <= code_int <= 239:
        return 'Neoplasms'
    elif code_int in [780, 781, 784] or 790 <= code_int <= 799:
        return 'Other_symptoms'
    elif 240 <= code_int <= 279 and code_int != 250:
        return 'Endocrine'
    elif 680 <= code_int <= 709 or code_int == 782:
        return 'Skin'
    elif 1 <= code_int <= 139:
        return 'Infectious'
    elif 290 <= code_int <= 319:
        return 'Mental'
    elif 280 <= code_int <= 289:
        return 'Blood'
    elif 320 <= code_int <= 359:
        return 'Nervous'
    elif 630 <= code_int <= 679:
        return 'Pregnancy'
    elif 360 <= code_int <= 389:
        return 'Sense_organs'
    elif 740 <= code_int <= 759:
        return 'Congenital'
    else:
        return 'Other'