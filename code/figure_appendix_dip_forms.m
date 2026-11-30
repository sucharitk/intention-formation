function figure_appendix_dip_forms
% FIGURE_APPENDIX_DIP_FORMS  Appendix Figure A1.
%
% Shows what the three candidate off-cue suppression forms predict across the
% context-specificity continuum, once their suppression has been matched at
% both ends of that continuum.
%
% The three forms are
%     power       psi_off = gamma^(-m)                 [used in the main text]
%     exponential psi_off = exp(-m*(gamma-1))
%     hyperbolic  psi_off = 1/(1 + m*(gamma-1))        [divisive normalisation]
%
% MATCHING. The forms are reparameterised by the total log-suppression s
% achieved at the implementation-intention level of specificity, and by
% relative specificity r = (gamma-1)/(gamma_ref-1). All three then give no
% suppression at r = 0 (a pure goal intention) and exactly exp(-s) at r = 1
% (a fully specified implementation intention). Any difference visible in the
% figure therefore lies strictly in the interior, which is the region no
% existing dataset samples.
%
% PANEL A: cumulative probability that the goal was attained at all. All three
% forms produce the predicted non-monotonic dip, but differ in its depth and
% location.
%
% PANEL B: the occasion-level rates. The rate of acting on the cued occasion
% is identical across forms, because amplification there is gamma in all
% three. Every difference resides in the non-cued occasions. This is why an
% experiment must record behaviour occasion by occasion rather than only
% whether the goal was eventually attained.
%
% Structure matches the toy example of Figure 1A: a sequence of routine states
% with one designated cue state.

% ------------------------------------------------------------------ setup
n_states  = 5;        % five occasions, as in a five-day week
cued      = 3;        % the nominated occasion
v         = 0.7;      % subjective value of the goal, relative to routine (=1)
s         = 2.5;      % total log-suppression at the reference specificity
gamma_ref = 4.0;      % reference (fully specified) level
beta      = 1;

delta  = gamma_ref - 1;
gammas = linspace(1, gamma_ref, 201);
forms  = {'power', 'exponential', 'hyperbolic'};

cols = [0.09 0.24 0.46;      % power
        0.85 0.45 0.10;      % exponential
        0.35 0.62 0.35];     % hyperbolic

P_cum   = zeros(numel(gammas), numel(forms));
P_cued  = zeros(numel(gammas), numel(forms));
P_off   = zeros(numel(gammas), numel(forms));

for f = 1:numel(forms)
    for i = 1:numel(gammas)
        g = gammas(i);
        psi_off = off_weight(g, s, delta, forms{f});

        % occasion-level probabilities of pursuing the goal
        p_state = zeros(1, n_states);
        for st = 1:n_states
            if st == cued, psi = g; else, psi = psi_off; end
            p_state(st) = softmax2(beta*psi*v, beta*1);
        end

        % cumulative attainment (Equation 7 of the main text)
        p = p_state(1);
        for st = 2:n_states
            p = p + (1-p)*p_state(st);
        end

        P_cum(i,f)  = p;
        P_cued(i,f) = p_state(cued);
        P_off(i,f)  = mean(p_state(setdiff(1:n_states, cued)));
    end
end

% ------------------------------------------------------------- diagnostics
fprintf('\nDip depth and location (relative to gamma = 1):\n');
fprintf('%-14s %10s %12s %12s\n', 'form', 'dip depth', 'at gamma', 'end value');
for f = 1:numel(forms)
    [mn, k] = min(P_cum(:,f));
    fprintf('%-14s %10.4f %12.2f %12.4f\n', forms{f}, ...
        P_cum(1,f) - mn, gammas(k), P_cum(end,f));
end
sep_cum = max(max(P_cum,[],2) - min(P_cum,[],2));
sep_off = max(max(P_off,[],2) - min(P_off,[],2));
fprintf('\nmax separation between forms, cumulative measure : %.4f\n', sep_cum);
fprintf('max separation between forms, off-cue occasions  : %.4f\n', sep_off);
fprintf('ratio (occasion-level advantage)                 : %.2f\n\n', sep_off/sep_cum);

% ---------------------------------------------------------------- plotting
figure('Color', 'w', 'Position', [100 100 560 620]);

% --- Panel A: cumulative attainment
subplot(2,1,1); hold on
for f = 1:numel(forms)
    plot(gammas, P_cum(:,f), 'LineWidth', 2.2, 'Color', cols(f,:));
end
% mark each minimum
for f = 1:numel(forms)
    [mn, k] = min(P_cum(:,f));
    plot(gammas(k), mn, 'v', 'MarkerSize', 6, 'MarkerFaceColor', cols(f,:), ...
        'MarkerEdgeColor', 'none');
end
yline(P_cum(1,1), ':', 'Color', [.5 .5 .5], 'LineWidth', 1);
hold off
xlabel('context specificity, \gamma');
ylabel({'cumulative probability', 'goal attained'});
title('A   Cumulative attainment', 'FontWeight', 'bold', 'HorizontalAlignment', 'left');
legend(forms, 'Location', 'southeast', 'Box', 'off');
set(gca, 'FontSize', 10, 'Box', 'off'); xlim([1 gamma_ref]);
text(1.05, P_cum(1,1), ' goal intention', 'FontSize', 8, ...
    'VerticalAlignment', 'bottom', 'Color', [.4 .4 .4]);

% --- Panel B: occasion-level rates
subplot(2,1,2); hold on
% cued occasion: identical across forms, so draw once in grey
plot(gammas, P_cued(:,1), '-', 'LineWidth', 2.6, 'Color', [.55 .55 .55]);
for f = 1:numel(forms)
    plot(gammas, P_off(:,f), 'LineWidth', 2.2, 'Color', cols(f,:));
end
hold off
xlabel('context specificity, \gamma');
ylabel({'probability of pursuit', 'on a single occasion'});
title('B   Occasion-level rates', 'FontWeight', 'bold', 'HorizontalAlignment', 'left');
legend([{'cued occasion (all forms)'}, ...
        cellfun(@(x) ['non-cued: ' x], forms, 'UniformOutput', false)], ...
        'Location', 'northwest', 'Box', 'off');
set(gca, 'FontSize', 10, 'Box', 'off'); xlim([1 gamma_ref]);

end


% =======================================================================
function w = off_weight(gamma, s, delta, form)
% Off-cue policy weight, parameterised so that all three forms give 1 at
% gamma = 1 and exp(-s) at gamma = 1 + delta. See Appendix A, Technical
% note A.1.
r = (gamma - 1) / delta;
switch form
    case 'power'
        val = s * log(1 + r*delta) / log(1 + delta);
    case 'exponential'
        val = s * r;
    case 'hyperbolic'
        val = log(1 + (exp(s) - 1) * r);
    otherwise
        error('Unknown form "%s".', form);
end
w = exp(-val);
end


function p = softmax2(a, b)
% Two-alternative softmax, written to avoid overflow.
d = max(min(a - b, 500), -500);
p = 1 ./ (1 + exp(-d));
end
