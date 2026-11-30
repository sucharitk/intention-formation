function nll = nll_dalton_study2(data, p_target_model, p_nontarget_model, n_subject)
% Empirical between-group variance of the GI-vs-II simple effect,
% derived directly from Dalton & Spiller (2012, p.607) reported
% F-statistics: F(1,200)=9.2 (one-goal), F(1,200)=0.40 (three-goal),
% via SE_diff = mean_diff/sqrt(F). Split evenly between the two
% (equal-n, independent) groups: Var(group) = Var(GI-vs-II diff)/2.
var_group = [0.0002011, 0.0002025] / 2;   % [one-goal, three-goal]
nll = 0;
for g = 1:2
    for i = 1:2
        D_model = p_target_model(g,i) - p_nontarget_model(g,i);
        D_obs = data(g,i);
        var_D = var_group(g);
        nll = nll + 0.5*log(2*pi*var_D) + ((D_obs - D_model)^2)/(2*var_D);
    end
end
end