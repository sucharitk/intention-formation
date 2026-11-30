% MAIN_SCRIPT.m

%% Exp 1 - Fitting Masicampo & Baumeister (2012)

% data from the paper
p_success = [.680 .955; .714 .367]; % rows: time condition, cols: goal vs. implementation intention

study = 'masicampo';  
n_subj_per_cond_masicampo = 25;

% fit models
fitResults_Masicampo = fit_models_dataset(p_success, study, n_subj_per_cond_masicampo);

% plot 
condition_labels = {'Planned Cue Available','Planned Cue Omitted'};
plot_all_model_comparisons(p_success, fitResults_Masicampo, condition_labels)

%% Exp 2 - Fitting Dalton & Spiller (2012) Study 1

p_success(:,:,1) = [.40 .61; .48 .43]; % rows: number of intentions, cols: goal vs. implementation intention
p_success(:,:,2) = [.48 .44; .42 .48]; % rows: number of intentions, cols: goal vs. implementation intention

study = 'dalton';  
n_subj_per_cond_dalton = 17;

fitResults_dalton = fit_models_dataset(p_success, study, n_subj_per_cond_dalton);

% Compare your model vs associative
plot_all_model_comparisons(p_success, fitResults_dalton, ...
    {'One Intention','Six Intentions'});

%% Exp 3 - Fitting Dalton & Spiller (2012) Study 2

p_success = [.002 .045; .006 -.003]; % rows: number of intentions, cols: goal vs. implementation intention

study = 'dalton_2';  
n_subj_per_cond_dalton2 = 54;

opt.fix_gamma_GI = false;
fitResults_Dalton_2 = fit_models_dataset(p_success, study, n_subj_per_cond_dalton2, opt);

% Compare your model vs associative
plot_all_model_comparisons(p_success, fitResults_Dalton_2, ...
    {'One Intention','Three Intentions'});

%% Exp 3 - Fitting Dalton & Spiller (2012) Study 2

%%% Fix gamma_GI to its theoretical value of 1 for nonzero df
%%% Reported in Supplementary S6
p_success = [.002 .045; .006 -.003]; % rows: number of intentions, cols: goal vs. implementation intention

study = 'dalton_2';  
n_subj_per_cond_dalton2 = 54;

opt.models = {'ACU','CA','LIM'};
opt.fix_gamma_GI = true;
fitResults_Dalton_2 = fit_models_dataset(p_success, study, n_subj_per_cond_dalton2, opt);

% Compare your model vs associative
plot_all_model_comparisons(p_success, fitResults_Dalton_2, ...
    {'One Intention','Three Intentions'});

%% Exp 4 - Fit van Timmeren & de Wit (2023) Study 1

% load data
data = readtable('vanTimmeren2023_Study1.xlsx', 'Sheet', 'SSG_IIGI_betw-subj_FINAL_OSF');

Testacc_sv = data.Testacc_sv;
Testacc_up = data.Testacc_up;
Testacc_sn = data.Testacc_sn;
Testacc_de = data.Testacc_de;

group = data.Group_II1_or_GI2;
included = data.incl;

gg = group==1 & included==1;
accu_II = [mean(Testacc_sv(gg)), mean(Testacc_up(gg)),...
    mean(Testacc_sn(gg)), mean(Testacc_de(gg))];
gg = group==2 & included==1;
accu_GI = [mean(Testacc_sv(gg)), mean(Testacc_up(gg)),...
    mean(Testacc_sn(gg)), mean(Testacc_de(gg))];

data2fit = [accu_GI; accu_II]';
data2fit = data2fit/100;

data2fit(data2fit==1) = .999;
data2fit(data2fit==0) = .001;

study = 'vanTimmeren';  
n_subj_per_cond_vanTimmeren_1 = 35;

fitResults_vanTimmeren_1 = fit_models_dataset(data2fit, study, n_subj_per_cond_vanTimmeren_1);

plot_all_model_comparisons(data2fit, fitResults_vanTimmeren_1, ...
    {'Still Valuable', 'Upvalued', 'Still Not Valuable', 'Devalued'});


%% Exp 5 - Fit van Timmeren & de Wit (2023) Study 2

data = readtable('vanTimmeren2023_Study2.xlsx', 'Sheet', 'SSG_IIGI_within-subj_FINAL_OSF');

Testacc_sv_II = data.Testacc_sv_II;
Testacc_up_II = data.Testacc_up_II;
Testacc_sn_II = data.Testacc_sn_II;
Testacc_de_II = data.Testacc_de_II;
Testacc_sv_GI = data.Testacc_sv_GI;
Testacc_up_GI = data.Testacc_up_GI;
Testacc_sn_GI = data.Testacc_sn_GI;
Testacc_de_GI = data.Testacc_de_GI;

included = logical(data.Incl);

accu_II = [Testacc_sv_II, Testacc_up_II,...
    Testacc_sn_II, Testacc_de_II];
accu_GI = [Testacc_sv_GI, Testacc_up_GI,...
    Testacc_sn_GI, Testacc_de_GI];

data2fit = [];
data2fit(:,:,1)=accu_GI(included, :)/100;
data2fit(:,:,2)=accu_II(included, :)/100;
data2fit(data2fit==1) = .999;
data2fit(data2fit==0) = .001;

%
study = 'vanTimmeren';  
n_subj_per_cond_vanTimmeren_2 = 1;


fitResults_vanTimmeren_2 = fit_models_dataset(data2fit, study, ...
    n_subj_per_cond_vanTimmeren_2);


% Compare your model vs associative
plot_all_model_comparisons(data2fit, fitResults_vanTimmeren_2, ...
    {'Still Valuable', 'Upvalued', 'Still Not Valuable', 'Devalued'});


plot_parameters(fitResults_vanTimmeren_2.ACU.params, {'Value', '\gamma_G_I', '\gamma_I_I', 'm'})

%% Model recovery Exp 2 - Dalton Study 1

p = [];
models = {'ACU','CA','PC','LIM'};
n_models = numel(models);
for nm = 1:n_models
    p.(models{nm}) = fitResults_dalton.(models{nm}).params;   % etc. for CA, PC, LIM
end
mr_dalton = run_model_recovery('dalton', ...
    n_subj_per_cond_dalton, struct('fitted_params', p, 'nSim', 200));

plot_model_recovery(mr_dalton)

%% Model recovery Exp 4 - van Timmeren Study 1

p = [];
models = {'ACU','CA','PC','LIM'};
n_models = numel(models);
for nm = 1:n_models
    p.(models{nm}) = fitResults_vanTimmeren_1.(models{nm}).params;   % etc. for CA, PC, LIM
end
mr_vanTimmeren_1 = run_model_recovery('vanTimmeren', ...
    n_subj_per_cond_vanTimmeren_1, struct('fitted_params', p, 'nSim', 200));

plot_model_recovery(mr_vanTimmeren_1)

%% Model recovery Exp 5 - van Timmeren Study 2

p = [];
models = {'ACU','CA','PC','LIM'};
n_models = numel(models);
for nm = 1:n_models
    p.(models{nm}) = fitResults_vanTimmeren_2.(models{nm}).params;   % etc. for CA, PC, LIM
end
mr_vanTimmeren_2 = run_model_recovery('vanTimmeren', ...
    n_subj_per_cond_vanTimmeren_2, struct('fitted_params', p, 'nSim', 200));

plot_model_recovery(mr_vanTimmeren_2)

%% Parameter recovery for Exp 5

run_recovery_vanTimmeren([], struct('true_params', fitResults_vanTimmeren_2.ACU.params));


%% Simulate toy example from paper showing the U-shaped pattern - Figure 2

simulate_IntentionFormation


%% Appendix A - Figure A1
figure_appendix_dip_forms

%% Toy example as a function of number of environmental opportunities - Supplementary Figure S1
simulate_IntentionFormation_environment

%% Toy example as a function of number of environmental reliability - Figure 2
simulate_IntentionFormation_reliability


%% Verify that only ACU produces reversals for Exp 1
verify_exp1_impossibility


%% Scan broad parameter space to check which models exhibit reversals with implementation intentions for Exp 2 and Exp 3 

rev = verify_reversal_scans;

