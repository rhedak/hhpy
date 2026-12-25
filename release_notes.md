# Release Notes

## v0.3.4
2026-12-25
last release, hhpy is no longer developed; no changes to the library code
- tprint and progressbar continue in the separate package hhbar: https://rhedak.github.io/hhbar/

## v0.3.3
2026-12-25
bugfixes for functions that raised errors
- hhpy.ds: top_n, top_n_coding, df_count, df_p, df_agg, df_rmsd, qagg, get_columns, lr and time_reg work with pandas 2
- hhpy.ds: get_df_corr ignores non-numeric columns again
- hhpy.ds: resample works with groupby and ignores non-numeric columns for mean / median
- hhpy.ds: rolling_lfit works for Series, groupby and columns named y
- hhpy.ds: time_reg no longer fails if there is no change point
- hhpy.plotting: heatmap, corrplot, countplot, q_barplot, aggplot2d and ordering by count work with pandas 2
- hhpy.ipython: wide_notebook no longer raises
- hhpy.ds: outlier_to_nan works again, with mean and std of the point to point differences taken per group
- hhpy.ds: butter_pass_filter defaults to lowpass, get_accuracy accepts lists
- hhpy.main: floor_signif, ceil_signif, dict_inv (defaults), get_repr (objects without attributes) and list_flatten (ragged lists) no longer raise
- hhpy.plotting: rmsdplot with hue, bubbleplot with many rows, from_to_plot and vlineplot without label and ax_tick_linebreaks without arguments no longer raise
- hhpy.modelling: get_coefs, Models.predict after k_split and Models.scoreplot no longer raise
- hhpy.plotting: q_plim returns plain numbers instead of one-element lists
- added the dependencies tables (for to_hdf / read_hdf) and jinja2 (for the highlight functions)

## v0.3.2
2026-12-24
maintenance release, no changes to the library code's behaviour
- requires Python 3.11 or 3.12
- numpy 1.x, pandas 2.x, matplotlib 3.7 and seaborn 0.12 are required, newer major or plot-changing versions are excluded
- removed the unused Pipfile and Pipfile.lock

## v0.2.9
2020-01-01
fixed version number problem on pypi

## v0.2.8
2020-09-01
hhpy.main
- bugfix: calling get_repr of BaseClass instances does not lead to permanently converting objects to string
hhpy.modelling
- bugfix: already having a pred column in your df doesn't lead to duplicate columns and thus errors when predicting

## v0.2.7
2020-08-27
hhpy.main
-- added silentcopy
hhpy.modelling
-- switched deepcopy to silentcopy

## v0.2.5
hhpy.modelling
-- bugfix update

## v0.2.4
hhpy.modelling
-- bugfix update

## v0.2.3
hhpy.modelling
-- bugfix update

## v0.2.2
hhpy.modelling
-- Models, Model can now handle split_groupby
-- removed unnecessary k split functionality

## v0.2.1
hhpy.main
-- Bugfix: assert_list can now handle Set

## v0.2.0
hhpy.modelling
-- Can now pass kwargs to fit
hhpy.ds
-- mpae: bugfix, now returns scalar value (as intended)
-- df_score: bugfix

## v0.1.9
hhpy.main
-- BaseClass and it's derived classes now support pickling
hhpy.ds
-- New scoring function mpae: mean absolute error over mean absolute value

## v0.1.8
hotfix

## v0.1.7
- hhpy.ds
  - k_split now supports splitting timestamps by a pre-defined value

## v0.1.6
- hhpy.modelling
  - can now specify multi output postfixes
  - bugfixes

## v0.1.5
- hhpy.modelling
  - can now specify multi output postfixes
  - bugfixes

## v0.1.4
- hhpy.modelling
  - class Model not supports setattr, a function that sets an attribute of all k instances of it's model
  - support for multi output one input regressors with attribute multi
  - various bugfixes
- hhpy.ds
  - function top_n supports passing a percentage with a max number
  - convenience function reformat_columns to unify column names
  - reworked df_score to work with the y_true, y_pred format

## v0.1.3
- hhpy.regression (new module)
  - Conv1DNN model: wrapper for keras.Conv1D
- hhpy.main
  - new functions
    - copy_function: returns a copy of a function (useful for defining repr rules) 
  - changes:
    - renamed 'force_list' to 'assert_list' for consistency
    - rename 'force_scalar' to 'assert_scalar' for consistency
  - bug fixes:
    - fixed repr
- hhpy.ds
  - new functions
    - rolling_lfit: calculate the rolling linear fit over a pandas Series
    - rank: rank a DataFrame column / Series according to criteria, supports groupby
- hhpy.plotting
  - new functions
    - cat_to_color: Encodes a categorical column as colors of a specified palette
- hhpy.modelling
  - k_split, train, predict and fit now support fit_type 'k_cross'
    - automatically split the data into k sub splits and cross validate
    - predict can choose between k_predict_type 'test' (return test prediction for each k group) and 'all' returns
      prediction for each k group
  - new functions
    - to_keras_3d: Turns a pandas DataFrame into a 3D array required by Keras

## v0.1.2
- new function: rolling_lfit -> calculate the rolling linear fit over a pandas Series
- reworked BaseClass and added generic (internal) _get_repr function for better extension methods
- get_repr supports rules for extending standard repr
- a lot of bugfixes
- documentation updates

## v0.1.1
- new class: DFMapping, creates a mapping from that unifies conventions for a DataFrame
- first unit tests
- documentation updates
- bugfixes

## v0.1.0
The documentation has been updated and many examples have been added. Bugs have been fixed in a number of functions. 
From the next version on I'm planning on having proper release notes...