function mr = run_model_recovery(dataset_type, nTotalSubjects, opts)
% RUN_MODEL_RECOVERY  Can AIC/BIC identify the generating model?
%
%   mr = RUN_MODEL_RECOVERY(dataset_type, nTotalSubjects, opts)
%
%   Generalises the Experiment 5 recovery analysis to any of the paradigms.
%   For each candidate model in turn it invents a dataset that model
%   generated, adds noise of the kind the real data carry, refits every
%   model, and records which one AIC and BIC select. Repeating this gives a
%   confusion matrix, P(selected | generated), and its Bayesian inversion,
%   P(generated | selected).
%
%   WHICH EXPERIMENTS THIS IS INFORMATIVE FOR
%   -----------------------------------------
%   Experiments 2, 4 and 5. Experiments 1 and 3 supply only four data values
%   against four free parameters, so three of the four models have no
%   residual degrees of freedom. A recovery analysis there would report
%   mostly on the parameter-count penalty rather than on goodness of fit, and
%   is reported as uninformative rather than run.
%
%   The participant-level analysis is available only where fitting is
%   per-participant, which among these paradigms means Experiment 5. For the
%   aggregate designs there is a single fit per dataset, so only the
%   group-level comparison exists.
%
%   NOISE
%   -----
%   Matched to the likelihood used for each dataset:
%     masicampo    binomial, nTotalSubjects observations per cell
%     dalton       binomial, n_days x nTotalSubjects x Neff per cell
%     vanTimmeren  binomial, nTotalSubjects x 32 per cell
%     dalton_2     Gaussian on difference scores, with the variance derived
%                  from the reported F statistics
%
%   INPUTS
%     dataset_type    as elsewhere in the pipeline
%     nTotalSubjects  as elsewhere; 1 signals per-participant data
%     opts            optional struct:
%       .fitted_params  struct with one field per model, holding the
%                       parameters estimated from the real data. REQUIRED.
%       .models         default {'ACU','CA','PC','LIM'}
%       .nSim           simulated datasets per generating model (default 50)
%       .nSubjects      synthetic participants, per-participant designs only
%       .sampling       'bootstrap' (default) or 'asis'
%       .estimator      'map' (default) or 'mle', passed to fit_models_dataset
%       .fix_gamma_GI   default false
%       .seed           default 20260901
%       .verbose        default true

if nargin < 3, opts = struct(); end
d = struct('fitted_params', [], 'models', [], 'nSim', 50, ...
           'nSubjects', 30, 'sampling', 'bootstrap', 'estimator', 'map', ...
           'fix_gamma_GI', false, 'seed', 20260901, 'verbose', true);
fn = fieldnames(d);
for i = 1:numel(fn)
    if ~isfield(opts, fn{i}) || isempty(opts.(fn{i})), opts.(fn{i}) = d.(fn{i}); end
end
if isempty(opts.models), opts.models = {'ACU','CA','PC','LIM'}; end

assert(~isempty(opts.fitted_params), ...
    'opts.fitted_params is required: the parameters estimated from the real data.');
if any(strcmp(dataset_type, {'masicampo','dalton_2'}))
    warning('run_model_recovery:saturated', ...
        ['%s has four data values against four free parameters, so three of ' ...
         'the four models have no residual degrees of freedom. Recovery here ' ...
         'reports mainly on the complexity penalty. Interpret with care.'], ...
        dataset_type);
end

models = opts.models;
nM     = numel(models);
per_subject = (nTotalSubjects == 1);
if per_subject, nsub = opts.nSubjects; else, nsub = 1; end

% For an aggregate design there is a single parameter set, so there is
% nothing to resample: every simulation uses the same true parameters and
% differs only in the noise drawn. Bootstrap sampling is silently equivalent
% to 'asis' here, but say so rather than leave it looking as though
% parameter variability were being sampled.
if ~per_subject && strcmpi(opts.sampling, 'bootstrap')
    opts.sampling = 'asis';
    if opts.verbose
        fprintf(['Note: %s is fitted in aggregate, so there is one parameter\n' ...
                 'set per model and sampling is set to ''asis''. Simulations\n' ...
                 'differ in noise only.\n'], dataset_type);
    end
end

rng(opts.seed, 'twister');

sel_g_AIC = zeros(nM, nM);  sel_g_BIC = zeros(nM, nM);
sel_s_AIC = zeros(nM, nM);  sel_s_BIC = zeros(nM, nM);
sum_dAIC  = zeros(nM, nM);  sum_dBIC  = zeros(nM, nM);

fit_opts = struct('models', {models}, 'estimator', opts.estimator, ...
                  'fix_gamma_GI', opts.fix_gamma_GI, ...
                  'saturated', false, 'verbose', false);

if opts.verbose
    fprintf('\nModel recovery on %s: %d models, %d simulations each\n', ...
        dataset_type, nM, opts.nSim);
    if per_subject
        fprintf('  per-participant fitting, %d synthetic participants\n', nsub);
    else
        fprintf('  aggregate fitting, one fit per simulated dataset\n');
    end
end

for gi = 1:nM
    gen = models{gi};
    src = opts.fitted_params.(gen);

    for sim = 1:opts.nSim

        % ---- true parameters --------------------------------------
        switch lower(opts.sampling)
            case 'bootstrap'
                trueP = src(randi(size(src,1), nsub, 1), :);
            case 'asis'
                assert(size(src,1) == nsub, '''asis'' needs matching sample sizes.');
                trueP = src;
            otherwise
                error('Unknown sampling mode "%s".', opts.sampling);
        end

        % ---- generate a dataset -----------------------------------
        for s = 1:nsub
            p_true = simulate_dataset(trueP(s,:), gen, dataset_type);
            d_s    = add_noise(p_true, dataset_type, nTotalSubjects);
            if s == 1
                D = nan([nsub size(d_s)]);
            end
            D(s,:,:,:) = d_s;  %#ok<AGROW>
        end
        if ~per_subject, D = squeeze(D); end

        % ---- fit every candidate ----------------------------------
        res = fit_models_dataset(D, dataset_type, nTotalSubjects, fit_opts);

        aic = cellfun(@(m) res.(m).AIC, models);
        bic = cellfun(@(m) res.(m).BIC, models);

        [~, wA] = min(aic); sel_g_AIC(gi, wA) = sel_g_AIC(gi, wA) + 1;
        [~, wB] = min(bic); sel_g_BIC(gi, wB) = sel_g_BIC(gi, wB) + 1;
        sum_dAIC(gi,:) = sum_dAIC(gi,:) + (aic - min(aic));
        sum_dBIC(gi,:) = sum_dBIC(gi,:) + (bic - min(bic));

        % ---- participant level, where it exists -------------------
        if per_subject
            k  = cellfun(@(m) res.(m).k_per_fit, models);
            np = res.(models{1}).n_per_fit;
            for s = 1:nsub
                nll_s = nan(1, nM);
                for mi = 1:nM
                    % Per-participant likelihood at that participant's own
                    % estimates, recovered from the stored predictions.
                    pred = squeeze(res.(models{mi}).fit(s,:,:,:));
                    nll_s(mi) = pred_nll(squeeze(D(s,:,:,:)), pred, ...
                                         dataset_type, nTotalSubjects);
                end
                % pred_nll is defined only for the paradigms fitted per
                % participant. Skip rather than select on NaN, which would
                % silently always return the first model.
                if any(~isfinite(nll_s)), continue; end
                a_s = 2*k + 2*nll_s;
                b_s = k*log(np) + 2*nll_s;
                [~, wa] = min(a_s); sel_s_AIC(gi, wa) = sel_s_AIC(gi, wa) + 1;
                [~, wb] = min(b_s); sel_s_BIC(gi, wb) = sel_s_BIC(gi, wb) + 1;
            end
        end

        if opts.verbose && mod(sim, 10) == 0
            fprintf('  %-4s %3d/%3d\n', gen, sim, opts.nSim);
        end
    end
end

% ---------------------------------------------------------------- outputs
mr.models        = models;
mr.dataset_type  = dataset_type;
mr.conf_g_AIC    = sel_g_AIC / opts.nSim;
mr.conf_g_BIC    = sel_g_BIC / opts.nSim;
mr.inv_g_AIC     = invert_confusion(sel_g_AIC);
mr.inv_g_BIC     = invert_confusion(sel_g_BIC);
mr.mean_dAIC     = sum_dAIC / opts.nSim;
mr.mean_dBIC     = sum_dBIC / opts.nSim;
mr.per_subject   = per_subject;
if per_subject
    mr.conf_s_AIC = sel_s_AIC / (opts.nSim*nsub);
    mr.conf_s_BIC = sel_s_BIC / (opts.nSim*nsub);
    mr.inv_s_AIC  = invert_confusion(sel_s_AIC);
    mr.inv_s_BIC  = invert_confusion(sel_s_BIC);
end
% ---- collapsed two-class summary --------------------------------------
% CA, PC and LIM all lack a mechanism for off-cue suppression, and the
% diagnostics reported in the paper show they are not separately identifiable
% in every design. Collapsing them into one class asks the question the model
% comparison is really being used to answer: can the criteria tell an account
% WITH off-cue suppression from accounts without it?
acu = find(strcmp(models, 'ACU'));
if ~isempty(acu)
    mr.collapsed_AIC = collapse_two_class(sel_g_AIC, acu);
    mr.collapsed_BIC = collapse_two_class(sel_g_BIC, acu);
    if per_subject
        mr.collapsed_subj_AIC = collapse_two_class(sel_s_AIC, acu);
        mr.collapsed_subj_BIC = collapse_two_class(sel_s_BIC, acu);
    end
end

mr.nSim = opts.nSim;
mr.opts = opts;

if opts.verbose, print_recovery(mr); end

end


% =======================================================================
function d = add_noise(p, dataset_type, nTotalSubjects)
% Adds noise of the kind the real data carry, matched to the likelihood.
switch dataset_type
    case 'masicampo'
        nobs = nTotalSubjects;
        d = binornd(nobs, p) / nobs;

    case 'dalton'
        Neff(:,:,1) = [1 1; 6 6];
        Neff(:,:,2) = [5 5; 5 5];
        nobs = 5 * nTotalSubjects * Neff;
        d = binornd(nobs, p) ./ nobs;

    case 'vanTimmeren'
        nobs = nTotalSubjects * 4*4*2;
        d = binornd(nobs, p) / nobs;

    case 'dalton_2'
        % Gaussian on difference scores. Variance from the F statistics
        % reported by Dalton and Spiller; mirrors nll_dalton_study2.
        var_group = [0.0002011, 0.0002025] / 2;
        d = p;
        for g = 1:2
            d(g,:) = p(g,:) + sqrt(var_group(g))*randn(1, size(p,2));
        end
        return    % difference scores are not proportions; no clamping

    otherwise
        error('add_noise: unknown dataset_type "%s".', dataset_type);
end
d(d == 1) = 0.999;
d(d == 0) = 0.001;
end


% =======================================================================
function nll = pred_nll(data, pred, dataset_type, nTotalSubjects)
% Negative log-likelihood of one participant's data under stored predictions.
% Mirrors negloglik.m; used only for the participant-level comparison.
eps_val = 1e-12;
switch dataset_type
    case 'vanTimmeren'
        w = nTotalSubjects * 4*4*2;
        pr = max(min(pred(:), 1-eps_val), eps_val);
        nll = -w * sum(data(:).*log(pr) + (1-data(:)).*log(1-pr));
    otherwise
        nll = NaN;   % participant-level comparison only defined for Exp 5
end
end


% =======================================================================
function c = collapse_two_class(counts, acu)
% Collapses the suppression-free models into one class and reports the 2x2
% rates plus balanced accuracy, which is the mean of the two hit rates and so
% is not inflated by the two classes containing different numbers of models.
other = setdiff(1:size(counts,1), acu);
gen_acu_sel_acu   = counts(acu, acu);
gen_acu_sel_other = sum(counts(acu, other));
gen_oth_sel_acu   = sum(counts(other, acu));
gen_oth_sel_other = sum(sum(counts(other, other)));

c.hit_ACU   = gen_acu_sel_acu   / max(gen_acu_sel_acu + gen_acu_sel_other, 1);
c.hit_other = gen_oth_sel_other / max(gen_oth_sel_acu + gen_oth_sel_other, 1);
c.false_ACU = gen_oth_sel_acu   / max(gen_oth_sel_acu + gen_oth_sel_other, 1);
c.balanced_accuracy = 0.5*(c.hit_ACU + c.hit_other);
end


% =======================================================================
function P = invert_confusion(counts)
% P(generated | selected), by Bayes' rule under equal priors: normalise the
% count matrix down its columns. Rows index the SELECTED model.
colsum = sum(counts, 1);
P = nan(size(counts));
for j = 1:size(counts,2)
    if colsum(j) > 0, P(j,:) = counts(:,j).' / colsum(j); end
end
end


% =======================================================================
function print_recovery(mr)
m = mr.models; nM = numel(m);

blocks = {'GROUP, AIC', mr.conf_g_AIC; 'GROUP, BIC', mr.conf_g_BIC};
if mr.per_subject
    blocks = [blocks; {'PARTICIPANT, AIC', mr.conf_s_AIC; ...
                       'PARTICIPANT, BIC', mr.conf_s_BIC}];
end

for b = 1:size(blocks,1)
    fprintf('\n=== %s: P(selected | generated) -- %s ===\n', ...
        upper(mr.dataset_type), blocks{b,1});
    fprintf('%-22s', 'generated \ selected');
    fprintf('%9s', m{:}); fprintf('%10s\n', 'correct');
    C = blocks{b,2};
    for i = 1:nM
        fprintf('%-22s', m{i});
        fprintf('%9.2f', C(i,:));
        fprintf('%10.2f\n', C(i,i));
    end
    fprintf('%-22s%*s%10.2f\n', 'mean', 9*nM, '', mean(diag(C)));
end

inv_blocks = {'GROUP, AIC', mr.inv_g_AIC; 'GROUP, BIC', mr.inv_g_BIC};
if mr.per_subject
    inv_blocks = [inv_blocks; {'PARTICIPANT, AIC', mr.inv_s_AIC; ...
                               'PARTICIPANT, BIC', mr.inv_s_BIC}];
end
for b = 1:size(inv_blocks,1)
    fprintf('\n=== INVERSION: P(generated | selected) -- %s ===\n', inv_blocks{b,1});
    fprintf('%-22s', 'selected \ generated');
    fprintf('%9s', m{:}); fprintf('\n');
    P = inv_blocks{b,2};
    for i = 1:nM
        fprintf('%-22s', m{i});
        for j = 1:nM
            if isnan(P(i,j)), fprintf('%9s', '--'); else, fprintf('%9.2f', P(i,j)); end
        end
        fprintf('\n');
    end
end

fprintf('\n=== balanced accuracy (mean of the confusion diagonal) ===\n');
fprintf('   group,       AIC: %.3f\n', mean(diag(mr.conf_g_AIC)));
fprintf('   group,       BIC: %.3f\n', mean(diag(mr.conf_g_BIC)));
if mr.per_subject
    fprintf('   participant, AIC: %.3f\n', mean(diag(mr.conf_s_AIC)));
    fprintf('   participant, BIC: %.3f\n', mean(diag(mr.conf_s_BIC)));
end

if isfield(mr, 'collapsed_AIC')
    fprintf('\n=== COLLAPSED: ACU versus the suppression-free class ===\n');
    fprintf('%-36s %8s %8s\n', '', 'AIC', 'BIC');
    rows = {'ACU generated -> ACU selected',      'hit_ACU'; ...
            'other generated -> other selected',  'hit_other'; ...
            'other generated -> ACU selected',    'false_ACU'; ...
            'balanced accuracy',                  'balanced_accuracy'};
    for r = 1:size(rows,1)
        fprintf('%-36s %8.2f %8.2f\n', rows{r,1}, ...
            mr.collapsed_AIC.(rows{r,2}), mr.collapsed_BIC.(rows{r,2}));
    end
    if isfield(mr, 'collapsed_subj_AIC')
        fprintf('\n  participant level:\n');
        for r = 1:size(rows,1)
            fprintf('  %-34s %8.2f %8.2f\n', rows{r,1}, ...
                mr.collapsed_subj_AIC.(rows{r,2}), mr.collapsed_subj_BIC.(rows{r,2}));
        end
    end
end

fprintf('\n=== mean AIC penalty relative to the best model ===\n');
fprintf('%-22s', 'generated');
fprintf('%9s', m{:}); fprintf('\n');
for i = 1:nM
    fprintf('%-22s', m{i});
    fprintf('%9.1f', mr.mean_dAIC(i,:)); fprintf('\n');
end
fprintf('\n');
end
