% RUN_ALL_RECOVERIES  Driver for the parameter and model recovery analyses.
%
% ONE CALL PER EXPERIMENT, NOT PER MODEL
% --------------------------------------
% run_model_recovery loops over the generating models internally. What has to
% be assembled model by model is the fitted_params struct: one field per
% model, holding the parameters estimated from the real data. That struct is
% what tells the function which parameter values to simulate from.
%
% WHICH EXPERIMENTS
% -----------------
% Experiments 2, 4 and 5. Experiments 1 and 3 supply four data values against
% four free parameters, so three of the four models have no residual degrees
% of freedom and a recovery analysis there would report mainly on the
% complexity penalty. They are excluded, and the exclusion is stated in the
% manuscript rather than left silent.
%
% RUNTIME
% -------
% Experiments 2 and 4 are a single aggregate fit per simulation, so 50
% simulations across four generating models is 200 fits and should take a few
% minutes. Experiment 5 fits every participant separately, so the same
% settings mean 200 x nSubjects fits; start with nSim = 20 to gauge it.

clear; close all;
outdir = fullfile(pwd, 'recovery_results');
if ~exist(outdir, 'dir'), mkdir(outdir); end
models = {'ACU','CA','PC','LIM'};



%% ======================================================================
%  EXPERIMENT 2 -- Dalton & Spiller, Study 1
%  Aggregate design: one fit per dataset, so there is one set of fitted
%  parameters and each simulation redraws only the noise. Group level only.
% ======================================================================
n_subj_2 = 17;
p_success_2 = load_dalton_study1();          % <-- your data-loading call
fit2 = fit_models_dataset(p_success_2, 'dalton', n_subj_2, ...
                          struct('models', {models}, 'verbose', true));

mr2 = run_model_recovery('dalton', n_subj_2, struct( ...
        'fitted_params', grab_params(fit2, models), ...
        'nSim',          50, ...
        'models',        {models}));

plot_model_recovery(mr2, struct('savepath', ...
    fullfile(outdir, 'recovery_exp2_dalton.png')));
save(fullfile(outdir, 'mr_exp2.mat'), 'mr2');


%% ======================================================================
%  EXPERIMENT 4 -- van Timmeren & de Wit, Study 1
%  Aggregate design (the intention manipulation was between participants).
%  This is the experiment with the largest margins, so recovery here should
%  confirm that the criteria work well where the data are informative.
% ======================================================================
n_subj_4 = 35;
p_success_4 = load_vanTimmeren_study1();     % <-- your data-loading call
fit4 = fit_models_dataset(p_success_4, 'vanTimmeren', n_subj_4, ...
                          struct('models', {models}, 'verbose', true));

mr4 = run_model_recovery('vanTimmeren', n_subj_4, struct( ...
        'fitted_params', grab_params(fit4, models), ...
        'nSim',          50, ...
        'models',        {models}));

plot_model_recovery(mr4, struct('savepath', ...
    fullfile(outdir, 'recovery_exp4_vanTimmeren.png')));
save(fullfile(outdir, 'mr_exp4.mat'), 'mr4');


%% ======================================================================
%  EXPERIMENT 5 -- van Timmeren & de Wit, Study 2
%  Per-participant design, signalled by nTotalSubjects = 1. This is the only
%  paradigm for which the participant-level analysis exists, since it is the
%  only one fitted individually.
%
%  'asis' reuses the real sample's parameters exactly, one synthetic
%  participant per real one, which preserves the true spread. 'bootstrap'
%  resamples them with replacement, which is preferable if you want more
%  synthetic participants than you have real ones.
% ======================================================================
p_success_5 = load_vanTimmeren_study2();     % <-- your data-loading call
fit5 = fit_models_dataset(p_success_5, 'vanTimmeren', 1, ...
                          struct('models', {models}, 'verbose', true));
nSubjects = size(fit5.ACU.params, 1);

mr5 = run_model_recovery('vanTimmeren', 1, struct( ...
        'fitted_params', grab_params(fit5, models), ...
        'nSim',          20, ...             % raise once you have timed it
        'nSubjects',     nSubjects, ...
        'sampling',      'asis', ...
        'models',        {models}));

plot_model_recovery(mr5, struct('savepath', ...
    fullfile(outdir, 'recovery_exp5_vanTimmeren.png')));
save(fullfile(outdir, 'mr_exp5.mat'), 'mr5');


%% ======================================================================
%  PARAMETER RECOVERY -- Experiment 5 only
%  Only this paradigm has individual-participant data, so it is the only one
%  in which a parameter can be recovered per participant and correlated
%  against its true value.
% ======================================================================
pr5 = run_recovery_vanTimmeren(fit5.ACU.params, struct( ...
        'nSim',     200, ...
        'sampling', 'asis'));
save(fullfile(outdir, 'pr_exp5.mat'), 'pr5');


%% ======================================================================
%  SUMMARY ACROSS EXPERIMENTS
%  The single table to report: how reliably the criteria identify an account
%  with off-cue suppression, in each design where the question is meaningful.
% ======================================================================
fprintf('\n\n================ RECOVERY SUMMARY ================\n');
fprintf('%-14s %10s %10s %10s %10s\n', 'experiment', ...
        'ACU hit', 'other hit', 'false ACU', 'balanced');
for s = {{'Exp 2', mr2}, {'Exp 4', mr4}, {'Exp 5', mr5}}
    lab = s{1}{1}; mr = s{1}{2};
    c = mr.collapsed_AIC;
    fprintf('%-14s %10.2f %10.2f %10.2f %10.2f\n', [lab ' (AIC)'], ...
            c.hit_ACU, c.hit_other, c.false_ACU, c.balanced_accuracy);
    c = mr.collapsed_BIC;
    fprintf('%-14s %10.2f %10.2f %10.2f %10.2f\n', [lab ' (BIC)'], ...
            c.hit_ACU, c.hit_other, c.false_ACU, c.balanced_accuracy);
end
fprintf(['\n"false ACU" is the rate at which the criteria select ACU when a\n' ...
         'suppression-free account generated the data. It is the number that\n' ...
         'answers the worry that the extra parameter lets the model absorb\n' ...
         'anything, so it belongs in the response letter alongside the\n' ...
         'diagonal.\n\n']);


%% ======================================================================
%  LOCAL FUNCTIONS
% ======================================================================
function p = grab_params(fitResults, models)
% Collects the fitted parameters into the struct run_model_recovery expects:
% one field per model, holding the estimates from the real data. Equivalent
% to writing out
%     p.ACU = fitResults.ACU.params;   p.CA = fitResults.CA.params;   etc.
p = struct();
for i = 1:numel(models)
    p.(models{i}) = fitResults.(models{i}).params;
end
end
