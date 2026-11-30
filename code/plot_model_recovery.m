function plot_model_recovery(mr, opts)
% PLOT_MODEL_RECOVERY  Confusion and inversion matrices from run_model_recovery.
%
%   plot_model_recovery(mr)
%   plot_model_recovery(mr, opts)
%
%   Draws the matrices as annotated heatmaps. Rows of each panel are the
%   GENERATING model for a confusion matrix, and the SELECTED model for an
%   inversion matrix; the diagonal is what matters in both.
%
%   The two answer different questions and both are worth showing. The
%   confusion matrix gives P(selected | generated): if this model generated
%   the data, how often is it chosen? The inversion gives
%   P(generated | selected): if this model was chosen, how often was it
%   really the generator? The second is the one that bears on a real dataset,
%   where the generator is unknown.
%
%   Only the group-level matrices are drawn, because that is how every
%   reported model comparison is performed: the likelihood is pooled across
%   participants and the models compared once on that total. The
%   participant-level matrices are still computed by run_model_recovery and
%   remain in the struct as conf_s_* and inv_s_*, but they describe a
%   comparison the paper does not make.
%
%   OPTIONS
%     .show       'confusion', 'inversion' or 'both' (default 'both')
%     .criterion  'AIC', 'BIC' or 'both' (default 'both')
%     .title      figure title (default derived from mr.dataset_type)
%     .savepath   if given, the figure is written here

if nargin < 2, opts = struct(); end
d = struct('show', 'both', 'criterion', 'both', ...
           'title', '', 'savepath', '');
fn = fieldnames(d);
for i = 1:numel(fn)
    if ~isfield(opts, fn{i}) || isempty(opts.(fn{i})), opts.(fn{i}) = d.(fn{i}); end
end
if isempty(opts.title)
    opts.title = sprintf('Model recovery: %s (%d simulations per model)', ...
        mr.dataset_type, mr.nSim);
end

models = mr.models;
nM     = numel(models);

% ---- assemble the panels to draw --------------------------------------
crits = pick(opts.criterion, {'AIC','BIC'});
shows = pick(opts.show,      {'confusion','inversion'});

panels = {};
for si = 1:numel(shows)
    for ci = 1:numel(crits)
        [M, rl, cl] = fetch(mr, shows{si}, crits{ci});
        if isempty(M), continue; end
        panels{end+1} = struct( ...
            'M', M, ...
            'name', sprintf('%s, %s', shows{si}, crits{ci}), ...
            'rowlab', rl, 'collab', cl);   %#ok<AGROW>
    end
end
assert(~isempty(panels), 'plot_model_recovery: nothing to draw with these options.');

nP   = numel(panels);
ncol = min(nP, numel(crits));
nrow = ceil(nP/ncol);

figure('Color', 'w', 'Position', [80 80 300*ncol + 120, 290*nrow + 90]);

for p = 1:nP
    ax = subplot(nrow, ncol, p);
    M  = panels{p}.M;

    imagesc(ax, M, [0 1]);
    colormap(ax, white_to_ink(64));
    axis(ax, 'square');
    set(ax, 'XTick', 1:nM, 'XTickLabel', models, ...
            'YTick', 1:nM, 'YTickLabel', models, ...
            'FontSize', 10, 'TickLength', [0 0]);

    % Annotate every cell, switching to white where the fill is dark.
    for i = 1:nM
        for j = 1:nM
            if isnan(M(i,j))
                txt = '--'; col = [0.5 0.5 0.5];
            else
                txt = sprintf('%.2f', M(i,j));
                if M(i,j) > 0.55, col = [1 1 1]; else, col = [0 0 0]; end
            end
            text(ax, j, i, txt, 'HorizontalAlignment', 'center', ...
                 'Color', col, 'FontSize', 10);
        end
    end

    % Outline the diagonal, which is what the panel is really reporting.
    hold(ax, 'on');
    for i = 1:nM
        rectangle(ax, 'Position', [i-0.5 i-0.5 1 1], 'EdgeColor', [0.85 0.2 0.2], ...
                  'LineWidth', 1.6);
    end
    hold(ax, 'off');

    title(ax, panels{p}.name, 'FontWeight', 'bold', 'FontSize', 11);
    xlabel(ax, panels{p}.collab);
    ylabel(ax, panels{p}.rowlab);
end

try
    sgtitle(opts.title, 'FontWeight', 'bold');
catch
    % sgtitle is unavailable in older releases; the panel titles suffice.
end

if ~isempty(opts.savepath)
    try
        exportgraphics(gcf, opts.savepath, 'Resolution', 300);
    catch
        print(gcf, opts.savepath, '-dpng', '-r300');
    end
    fprintf('Figure written to %s\n', opts.savepath);
end

end


% =======================================================================
function out = pick(choice, all_of)
if strcmpi(choice, 'both'), out = all_of; else, out = {choice}; end
end


% =======================================================================
function [M, rowlab, collab] = fetch(mr, show, crit)
% Returns the requested group-level matrix and its labels, or empty if absent.
if strcmp(show, 'confusion')
    f = sprintf('conf_g_%s', crit);
    rowlab = 'generating model'; collab = 'selected model';
else
    f = sprintf('inv_g_%s', crit);
    rowlab = 'selected model';   collab = 'generating model';
end
if isfield(mr, f), M = mr.(f); else, M = []; end
end


% =======================================================================
function cmap = white_to_ink(n)
% Sequential white-to-dark map, built here so no toolbox is needed.
a = [1.00 1.00 1.00; 0.86 0.90 0.94; 0.55 0.68 0.81; ...
     0.26 0.44 0.64; 0.09 0.21 0.36];
xi = linspace(1, size(a,1), n);
cmap = [interp1(1:size(a,1), a(:,1), xi).', ...
        interp1(1:size(a,1), a(:,2), xi).', ...
        interp1(1:size(a,1), a(:,3), xi).'];
end
