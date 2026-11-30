function mr = run_model_recovery_vanTimmeren(nSim, opts)
% RUN_MODEL_RECOVERY_VANTIMMEREN  Can AIC/BIC identify the generating model?
%
%   mr = RUN_MODEL_RECOVERY_VANTIMMEREN(nSim)
%   mr = RUN_MODEL_RECOVERY_VANTIMMEREN(nSim, opts)
%
%   WHAT THIS DOES, AND WHY
%   -----------------------
%   Parameter recovery asks whether the data can pin down the parameters of
%   a model we already assume to be correct. Model recovery asks something
%   different and, for our purposes, more important: if one of the four
%   candidate accounts really did generate the data, would our model
%   comparison procedure actually point to it?
%
%   The procedure is:
%     1. Pick a generating model, e.g. LIM.
%     2. Invent a sample of synthetic participants whose parameters come
%        from the values LIM produced when fitted to the real data, so the
%        simulated behaviour resembles real behaviour rather than some
%        arbitrary corner of parameter space.
%     3. Generate data with realistic trial-level noise.
%     4. Fit ALL candidate models and record which one AIC and BIC select.
%     5. Repeat many times, for every generating model in turn.
%
%   Results are reported as a confusion matrix, P(selected | generated),
%   and its Bayesian inversion, P(generated | selected).
%
%   HOW BIC IS COMPUTED  (changed from the previous version)
%   -------------------------------------------------------
%   For Experiment 5 every participant is fitted separately, so each
%   participant's parameters are estimated from that participant's own
%   observations and from nobody else's. BIC's complexity penalty is
%   k*log(n), and the relevant n is therefore the number of observations
%   behind each individual fit, not the number in the whole sample. The
%   defensible group-level quantity is the sum of the per-participant BICs:
%
%       BIC = sum_s [ k_s*log(n_s) + 2*nll_s ]
%           = k_per_fit*log(n_subject)*nSubjects + 2*nll_pooled
%
%   The earlier version instead used k_total*log(N_total), treating all
%   parameters as though estimated jointly from the pooled sample. That
%   inflates the penalty substantially -- with 30 participants and 256
%   observations each, log(7680) = 8.95 against log(256) = 5.55, so each
%   extra parameter costs 61% more than it should. This is not a cosmetic
%   difference: it was large enough to reverse which model BIC selected.
%
%   Both quantities are computed and returned. The per-participant version
%   is primary; the pooled version is retained so the sensitivity of the
%   conclusion to this choice can be reported openly rather than hidden.
%
%   NOTE ON THE LIKELIHOOD
%   ----------------------
%   Parameters are estimated by maximising the regularised (MAP) objective,
%   exactly as in the main analysis. AIC and BIC are then computed from the
%   PURE negative log-likelihood re-evaluated at those estimates, because
%   the information criteria are defined in terms of the likelihood. The
%   same correction is needed in fit_models_dataset.m.
%
%   INPUTS
%     nSim   number of simulated datasets per generating model (default 20)
%     opts   optional struct:
%       .fitted_params   struct with one field per model, each an
%                        nSub x 4 matrix of parameters estimated from the
%                        real Experiment 5 data, e.g.
%                            p.ACU = fitResults.ACU.params;   etc.
%                        Only the models actually used need be present.
%                        REQUIRED.
%       .model_set       'full'    -> {'ACU','CA','PC','LIM'} (default)
%                        'reduced' -> {'ACU','CA'} only
%                        Use 'reduced' for the comparison that carries
%                        content in this design: LIM's load-dependent
%                        interference cannot express itself when the number
%                        of intentions is fixed, and PC's compression
%                        reduces to a change of decision precision when the
%                        default policy is uniform, as it necessarily is in
%                        a balanced two-alternative task. Both remain
%                        informative in Experiments 2 and 3, where load and
%                        stimulus frequencies do vary.
%       .models          explicit cell array, overrides .model_set
%       .nSubjects       synthetic participants per dataset (default 30)
%       .trials_per_cell default 32 (= 4 blocks x 4 repeats x 2 stimuli)
%       .sampling        'bootstrap' (default) or 'asis'
%       .nStarts         optimiser restarts (default 1, matching the real
%                        pipeline)
%       .seed            default 20260826
%       .verbose         default true
%
%   OUTPUT (struct mr)
%     .models
%     .conf_group_AIC,  .conf_group_BIC    P(selected | generated)
%     .conf_subj_AIC,   .conf_subj_BIC
%     .conf_group_BICp                     pooled-N BIC, for comparison
%     .inv_*                               P(generated | selected)
%     .acc_*                               diagonals
%     .mean_dAIC, .mean_dBIC, .mean_dBICp  mean penalty from the winner
%     .nll_equiv                           mean |difference| in pooled
%                                          negative log-likelihood between
%                                          every pair of models. A value at
%                                          or near zero means two models
%                                          are producing identical fits and
%                                          are therefore not distinct
%                                          accounts in this design.
%     .theta_mean, .theta_sd               mean and across-participant sd of
%                                          each model's fourth parameter,
%                                          by generating model. A fourth
%                                          parameter that barely moves is a
%                                          further sign of redundancy.
%     .raw

% ------------------------------------------------------------------ setup
if nargin < 1 || isempty(nSim), nSim = 20; end
if nargin < 2, opts = struct(); end

defaults = struct( ...
    'fitted_params',   [], ...
    'model_set',       'full', ...
    'models',          [], ...
    'nSubjects',       30, ...
    'trials_per_cell', 4*4*2, ...
    'sampling',        'bootstrap', ...
    'nStarts',         1, ...
    'seed',            20260826, ...
    'verbose',         true);
fn = fieldnames(defaults);
for i = 1:numel(fn)
    if ~isfield(opts, fn{i}) || isempty(opts.(fn{i}))
        opts.(fn{i}) = defaults.(fn{i});
    end
end

% Resolve which models to include.
if isempty(opts.models)
    switch lower(opts.model_set)
        case 'full'
            opts.models = {'ACU', 'CA', 'PC', 'LIM'};
        case 'reduced'
            opts.models = {'ACU', 'CA'};
        otherwise
            error('model_set must be ''full'' or ''reduced'', or pass .models.');
    end
end

assert(~isempty(opts.fitted_params), ...
    ['opts.fitted_params is required. Pass a struct of the per-subject ' ...
     'parameters estimated from the real data, one field per model.']);

models       = opts.models;
nM           = numel(models);
dataset_type = 'vanTimmeren';
nSub         = opts.nSubjects;
nTrials      = opts.trials_per_cell;

for i = 1:nM
    assert(isfield(opts.fitted_params, models{i}), ...
        'opts.fitted_params is missing field "%s".', models{i});
end

rng(opts.seed, 'twister');

% Observation counts. Each participant contributes one proportion per cell,
% backed by nTrials binary observations, across 4 stimulus types x 2
% intention conditions.
N_subj  = nTrials * 8;          % observations behind ONE participant's fit
N_total = nSub * N_subj;        % observations in the whole sample

fmin_opts = optimset('Display', 'off');

% Storage
sel_group_AIC  = zeros(nM, nM);
sel_group_BIC  = zeros(nM, nM);
sel_group_BICp = zeros(nM, nM);
sel_subj_AIC   = zeros(nM, nM);
sel_subj_BIC   = zeros(nM, nM);
sum_dAIC       = zeros(nM, nM);
sum_dBIC       = zeros(nM, nM);
sum_dBICp      = zeros(nM, nM);
sum_nlldiff    = zeros(nM, nM);
sum_theta_mu   = zeros(nM, nM);
sum_theta_sd   = zeros(nM, nM);
nCell          = 0;
raw            = struct('gen', {}, 'sim', {}, 'AIC', {}, 'BIC', {}, ...
                        'BIC_pooled', {}, 'nll', {}, 'mean_true_m', {});

if opts.verbose
    fprintf('Model recovery: %d models, %d simulations each\n', nM, nSim);
    fprintf('  models: %s\n', strjoin(models, ', '));
    fprintf('  %d synthetic participants, %d trials/cell, sampling = %s\n', ...
        nSub, nTrials, opts.sampling);
    fprintf('  BIC uses n = %d (per participant), not %d (pooled)\n', ...
        N_subj, N_total);
    fprintf('  approx %d model fits total\n\n', nM*nSim*nM*nSub);
end

% ------------------------------------------------------------- main loops
for gi = 1:nM
    gen_model = models{gi};
    src = opts.fitted_params.(gen_model);

    for sim = 1:nSim

        % ---- draw true parameters for this synthetic sample ----------
        switch lower(opts.sampling)
            case 'bootstrap'
                idx = randi(size(src,1), nSub, 1);
                trueP = src(idx, :);
            case 'asis'
                assert(size(src,1) == nSub, ...
                    '''asis'' needs nSubjects to equal the number of real subjects.');
                trueP = src;
            otherwise
                error('Unknown sampling mode "%s".', opts.sampling);
        end

        % ---- generate one synthetic dataset -------------------------
        D = zeros(nSub, 4, 2);
        for s = 1:nSub
            p_true = simulate_dataset(trueP(s,:), gen_model, dataset_type);
            counts = binornd(nTrials, p_true);
            d = counts / nTrials;
            d(d == 1) = 0.999;      % same clamping as the real analysis
            d(d == 0) = 0.001;
            D(s,:,:) = d;
        end

        % ---- fit every candidate model to it ------------------------
        nll_pooled = zeros(1, nM);
        nll_subj   = zeros(nSub, nM);
        k_per_fit  = zeros(1, nM);
        theta_fit  = nan(nSub, nM);   % each model's 4th parameter

        for fi = 1:nM
            fit_model     = models{fi};
            k_per_fit(fi) = get_num_params(fit_model, dataset_type);

            x0_base = 0.5 * ones(k_per_fit(fi), 1);
            x0_base(3) = 1;
            ub = 30 * ones(k_per_fit(fi), 1);
            A = zeros(1, k_per_fit(fi)); A(2:3) = [1 -1];
            b = -0.05;

            for s = 1:nSub
                d = squeeze(D(s,:,:));

                objfun = @(x) negloglik_regularized(x, fit_model, d, dataset_type, 1);

                best_obj = Inf; best_x = x0_base;
                for r = 1:opts.nStarts
                    if r == 1
                        x0 = x0_base;
                    else
                        x0 = x0_base + 1.5*randn(k_per_fit(fi),1);
                        if x0(2) >= x0(3) - 0.05
                            lo = min(x0(2),x0(3)); hi = max(x0(2),x0(3));
                            x0(2) = lo - 0.05; x0(3) = hi;
                        end
                        x0 = min(x0, ub - 0.1);
                    end
                    try
                        [xr, fr] = fmincon(objfun, x0, A, b, [], [], [], ub, [], fmin_opts);
                    catch
                        continue
                    end
                    if fr < best_obj, best_obj = fr; best_x = xr; end
                end

                % Score with the PURE likelihood, not the MAP objective.
                nll_subj(s,fi) = negloglik(best_x, fit_model, d, dataset_type, 1);

                p_hat = transform_params(best_x, fit_model, dataset_type);
                theta_fit(s,fi) = p_hat(end);
            end

            nll_pooled(fi) = sum(nll_subj(:,fi));
        end

        % ---- group-level information criteria -----------------------
        % AIC's penalty does not involve n, so summing per-participant
        % AICs and using k_total give the same answer.
        k_total = k_per_fit * nSub;
        AIC = 2*k_total + 2*nll_pooled;

        % BIC, per-participant definition (PRIMARY). Each participant's
        % parameters are estimated from that participant's N_subj
        % observations, so that is the n entering the penalty.
        BIC = k_per_fit*log(N_subj)*nSub + 2*nll_pooled;

        % BIC, pooled definition (for transparency only). Treats all
        % parameters as jointly estimated from the full sample, which
        % overstates the penalty when fitting is per-participant.
        BIC_pooled = k_total*log(N_total) + 2*nll_pooled;

        [~, wA]  = min(AIC);        sel_group_AIC(gi, wA)   = sel_group_AIC(gi, wA) + 1;
        [~, wB]  = min(BIC);        sel_group_BIC(gi, wB)   = sel_group_BIC(gi, wB) + 1;
        [~, wBp] = min(BIC_pooled); sel_group_BICp(gi, wBp) = sel_group_BICp(gi, wBp) + 1;

        sum_dAIC(gi,:)  = sum_dAIC(gi,:)  + (AIC        - min(AIC));
        sum_dBIC(gi,:)  = sum_dBIC(gi,:)  + (BIC        - min(BIC));
        sum_dBICp(gi,:) = sum_dBICp(gi,:) + (BIC_pooled - min(BIC_pooled));

        % ---- likelihood-equivalence diagnostic ----------------------
        % If two models always achieve the same likelihood, they are not
        % separate accounts in this design, whatever their parameter
        % counts. Accumulated over every generating model and simulation.
        for a = 1:nM
            for c = 1:nM
                sum_nlldiff(a,c) = sum_nlldiff(a,c) + abs(nll_pooled(a) - nll_pooled(c));
            end
        end
        nCell = nCell + 1;

        % ---- fourth-parameter spread --------------------------------
        sum_theta_mu(gi,:) = sum_theta_mu(gi,:) + mean(theta_fit, 1);
        sum_theta_sd(gi,:) = sum_theta_sd(gi,:) + std(theta_fit, 0, 1);

        % ---- participant-level information criteria ------------------
        for s = 1:nSub
            aic_s = 2*k_per_fit + 2*nll_subj(s,:);
            bic_s = k_per_fit*log(N_subj) + 2*nll_subj(s,:);
            [~, wa] = min(aic_s); sel_subj_AIC(gi, wa) = sel_subj_AIC(gi, wa) + 1;
            [~, wb] = min(bic_s); sel_subj_BIC(gi, wb) = sel_subj_BIC(gi, wb) + 1;
        end

        raw(end+1) = struct('gen', gen_model, 'sim', sim, 'AIC', AIC, ...
            'BIC', BIC, 'BIC_pooled', BIC_pooled, 'nll', nll_pooled, ...
            'mean_true_m', mean(trueP(:,4))); %#ok<AGROW>

        if opts.verbose
            fprintf('  %-4s sim %2d/%2d -> AIC: %-4s   BIC: %-4s\n', ...
                gen_model, sim, nSim, models{wA}, models{wB});
        end
    end
end

% ---------------------------------------------------------------- outputs
mr.models          = models;
mr.conf_group_AIC  = sel_group_AIC  / nSim;
mr.conf_group_BIC  = sel_group_BIC  / nSim;
mr.conf_group_BICp = sel_group_BICp / nSim;
mr.conf_subj_AIC   = sel_subj_AIC   / (nSim*nSub);
mr.conf_subj_BIC   = sel_subj_BIC   / (nSim*nSub);

mr.acc_group_AIC   = diag(mr.conf_group_AIC).';
mr.acc_group_BIC   = diag(mr.conf_group_BIC).';
mr.acc_group_BICp  = diag(mr.conf_group_BICp).';
mr.acc_subj_AIC    = diag(mr.conf_subj_AIC).';
mr.acc_subj_BIC    = diag(mr.conf_subj_BIC).';

mr.mean_dAIC       = sum_dAIC  / nSim;
mr.mean_dBIC       = sum_dBIC  / nSim;
mr.mean_dBICp      = sum_dBICp / nSim;

% Inversion matrices, P(generated | selected), obtained from the confusion
% counts by Bayes' rule under equal prior probability for each generating
% model -- which amounts to normalising down the columns rather than across
% the rows.
mr.inv_group_AIC  = invert_confusion(sel_group_AIC);
mr.inv_group_BIC  = invert_confusion(sel_group_BIC);
mr.inv_group_BICp = invert_confusion(sel_group_BICp);
mr.inv_subj_AIC   = invert_confusion(sel_subj_AIC);
mr.inv_subj_BIC   = invert_confusion(sel_subj_BIC);

mr.nll_equiv  = sum_nlldiff  / max(nCell, 1);
mr.theta_mean = sum_theta_mu / nSim;
mr.theta_sd   = sum_theta_sd / nSim;

mr.N_subj    = N_subj;
mr.N_total   = N_total;
mr.nSim      = nSim;
mr.nSubjects = nSub;
mr.raw       = raw;

if opts.verbose
    print_confusion(mr);
end

end


% =======================================================================
function P = invert_confusion(counts)
% INVERT_CONFUSION  Turn P(selected | generated) into P(generated | selected).
%
%   counts(i,j) is the number of times data generated by model i were
%   assigned to model j.
%
%   The returned matrix P has rows indexed by the SELECTED model and
%   columns by the GENERATING model, so P(j,i) is the probability that data
%   assigned to model j were in fact generated by model i. Under equal
%   prior probability for each generating model, Bayes' rule reduces to
%   normalising each column of the count matrix.
%
%   A row of NaN means that model was never selected, so there is nothing
%   to condition on.

colsum = sum(counts, 1);
P = nan(size(counts));
for j = 1:size(counts, 2)
    if colsum(j) > 0
        P(j,:) = counts(:,j).' / colsum(j);
    end
end

end


% =======================================================================
function print_confusion(mr)
% Print confusion matrices, inversions, decisiveness, and the degeneracy
% diagnostics.

m = mr.models; nM = numel(m);

blocks = { ...
    'GROUP-LEVEL, AIC',                    mr.conf_group_AIC,  mr.acc_group_AIC; ...
    'GROUP-LEVEL, BIC (per-participant n)', mr.conf_group_BIC,  mr.acc_group_BIC; ...
    'GROUP-LEVEL, BIC (pooled n)',          mr.conf_group_BICp, mr.acc_group_BICp; ...
    'PARTICIPANT-LEVEL, AIC',              mr.conf_subj_AIC,   mr.acc_subj_AIC;  ...
    'PARTICIPANT-LEVEL, BIC',              mr.conf_subj_BIC,   mr.acc_subj_BIC};

for b = 1:size(blocks,1)
    fprintf('\n=== %s ===\n', blocks{b,1});
    fprintf('%-22s', 'generated \ selected');
    fprintf('%8s', m{:}); fprintf('%10s\n', 'correct');
    C = blocks{b,2};
    for i = 1:nM
        fprintf('%-22s', m{i});
        fprintf('%8.2f', C(i,:));
        fprintf('%10.2f\n', C(i,i));
    end
    fprintf('%-22s%*s%10.2f\n', 'mean', 8*nM, '', mean(blocks{b,3}));
end

inv_blocks = { ...
    'GROUP-LEVEL, AIC',                    mr.inv_group_AIC; ...
    'GROUP-LEVEL, BIC (per-participant n)', mr.inv_group_BIC; ...
    'PARTICIPANT-LEVEL, AIC',              mr.inv_subj_AIC;  ...
    'PARTICIPANT-LEVEL, BIC',              mr.inv_subj_BIC};

for b = 1:size(inv_blocks,1)
    fprintf('\n=== INVERSION: P(generated | selected) -- %s ===\n', inv_blocks{b,1});
    fprintf('%-22s', 'selected \ generated');
    fprintf('%8s', m{:}); fprintf('%10s\n', 'diagonal');
    P = inv_blocks{b,2};
    for i = 1:nM
        fprintf('%-22s', m{i});
        for j = 1:nM
            if isnan(P(i,j)), fprintf('%8s', '--'); else, fprintf('%8.2f', P(i,j)); end
        end
        if isnan(P(i,i)), fprintf('%10s\n', 'never sel'); else, fprintf('%10.2f\n', P(i,i)); end
    end
end

fprintf('\n=== mean AIC penalty relative to the best model ===\n');
print_matrix(mr.mean_dAIC, m, 'generated');
fprintf('\n=== mean BIC penalty relative to the best model (per-participant n) ===\n');
print_matrix(mr.mean_dBIC, m, 'generated');
fprintf('\n=== mean BIC penalty relative to the best model (pooled n) ===\n');
print_matrix(mr.mean_dBICp, m, 'generated');

% ---- degeneracy diagnostics -----------------------------------------
fprintf('\n=== mean |difference| in negative log-likelihood between models ===\n');
fprintf('(a value near zero means the two models achieve identical fits\n');
fprintf(' and are therefore not distinct accounts in this design)\n');
print_matrix(mr.nll_equiv, m, '');

fprintf('\n=== across-participant sd of each model''s 4th parameter ===\n');
fprintf('(row = generating model, column = fitted model; a parameter with\n');
fprintf(' little spread is doing no work and may be unidentifiable)\n');
print_matrix(mr.theta_sd, m, 'generated');

fprintf(['\nHow to read this:\n' ...
         '  Confusion, P(selected | generated), read across rows: if this\n' ...
         '    model were true, would the procedure find it?\n' ...
         '  Inversion, P(generated | selected), read across rows: given the\n' ...
         '    comparison picked this model, how much should we believe it?\n' ...
         '    This is the question that arises with real data, and for the\n' ...
         '    most flexible model in a set it is usually the more sober\n' ...
         '    number, since that model absorbs misattributions.\n' ...
         '  Penalty matrices show whether wins were decisive or marginal.\n' ...
         '  The two BIC variants differ only in the n entering k*log(n).\n' ...
         '    Report the per-participant version, since that matches how\n' ...
         '    the parameters were estimated, and state the choice.\n']);

end


% =======================================================================
function print_matrix(M, labels, rowhdr)
% Print a labelled square matrix.

nM = numel(labels);
fprintf('%-22s', rowhdr);
fprintf('%9s', labels{:}); fprintf('\n');
for i = 1:nM
    fprintf('%-22s', labels{i});
    for j = 1:nM
        v = M(i,j);
        if isnan(v)
            fprintf('%9s', '--');
        elseif abs(v) >= 100
            fprintf('%9.0f', v);
        elseif abs(v) >= 1
            fprintf('%9.1f', v);
        else
            fprintf('%9.3f', v);
        end
    end
    fprintf('\n');
end

end
