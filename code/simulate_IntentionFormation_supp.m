
function simulate_IntentionFormation_supp
%% The computational optimality of implementation intentions for goal pursuit
% Sucharit Katyal, Thor Grünbaum, and Søren Kyllingsbæk
%
% Code to simulate toy example in the paper
% Model where instead of doing gamma^(-m), we suppress only by 1/m
%

beta = 1;
softmax_fn = @(d1,d2) exp(beta * d1) ./ (exp(beta * d1) + exp(beta * d2));

%
subjval_intents = [.05:.1:.25, .75:.5:2] ; % range of expected values of intention setting

context_specificities = 1:.05:20; % range of state selectivities

n_states = 4; % number of future states
cued_state = 2; % state set for transitioning to goal during implementation intention
m = [1, 2, 4, 10]; % anticipated execution reliability / suppression exponent

n_subjval = numel(subjval_intents);
n_contspec = numel(context_specificities);
nm = numel(m);
trans_prob = NaN(n_subjval, n_contspec, n_states);
p_goal = NaN(n_subjval, n_contspec, nm);

figure,
cols = colorSpectrum(n_subjval*2.2);
cols = cols([1:3,5:7],:);
cols = cols(end:-1:1,:);

for mm = 1:nm
    for vi = 1:n_subjval
        value = subjval_intents(vi);
        for gg = 1:n_contspec
            gamma = context_specificities(gg);

            % suppress context specicificity non-cued states
            % ss = 1/m(mm);
            psi = 1/(1+m(mm)*(gamma-1));
            % psi = 1/exp(m(mm)*(gamma-1));
            trans_prob(vi,gg,:) = softmax_fn(psi*value, 1);

            % heighten context specificity from cued state
            psi = gamma;
            trans_prob(vi,gg,cued_state) = softmax_fn(psi*value, 1);

            p_goal(vi,gg,mm) = trans_prob(vi,gg,1);
            for ns = 2:n_states
                p_goal(vi,gg,mm) = p_goal(vi,gg,mm) + (1-p_goal(vi,gg,mm))*trans_prob(vi,gg,ns);
            end
        end
        subplot(1,nm,mm)

        plot(context_specificities, p_goal(:,:,mm)', 'LineWidth', 2.5)
        xlabel('state selectivity', 'FontSize', 14)
        xticks([])
        % yticks([.75 1])
    end
    ax = gca;
    ax.ColorOrder = cols;
    ax.FontSize = 12;
    ax.XLim = [.75 5];
end

end