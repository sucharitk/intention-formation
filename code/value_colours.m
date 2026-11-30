function cols = value_colours(nv, darken)
% VALUE_COLOURS  Green-to-red palette for lines indexed by subjective value.
%
%   cols = VALUE_COLOURS(nv)
%   cols = VALUE_COLOURS(nv, darken)
%
%   Returns an nv x 3 matrix of RGB triples running from green (lowest value)
%   through to red (highest), with the desaturated olive midpoint omitted so
%   that the lower half of the lines read as clearly green and the upper half
%   as clearly red. This is the distinction the figures rely on: the
%   value-by-specificity interaction reverses between low and high value, so
%   the two halves need to be separable at a glance.
%
%   The palette reproduces exactly what the original toy simulation intended.
%   That code called colorSpectrum(nv*2.2) and selected rows [1:3, 5:7],
%   which for six lines gives
%
%       [0 1 0; 1/6 5/6 0; 2/6 4/6 0; 4/6 2/6 0; 5/6 1/6 0; 1 0 0]
%
%   i.e. nv+1 equally spaced points along a green-to-red ramp with the middle
%   one dropped. Constructing it directly, as here, removes the dependency on
%   colorSpectrum and generalises to any number of lines.
%
%   INPUTS
%     nv      number of lines
%     darken  optional scalar in (0, 1] multiplying every channel, for
%             legibility on white (default 1, i.e. unchanged). Pure green at
%             [0 1 0] is bright on a white background; a value of about 0.85
%             takes the edge off without losing the hue distinction.
%
%   NOTE ON APPLYING IT. Setting an axes ColorOrder property has no effect on
%   lines that have already been drawn, and each call to subplot creates axes
%   with the default order. The palette must therefore either be assigned
%   before plotting or, as in the accompanying functions, passed to plot
%   line by line through the 'Color' argument.

if nargin < 2 || isempty(darken), darken = 1; end
assert(nv >= 2, 'value_colours: need at least two lines.');
assert(darken > 0 && darken <= 1, 'value_colours: darken must be in (0, 1].');

if mod(nv, 2) == 0
    % Even number of lines: take nv+1 equally spaced points and drop the
    % middle one, which is the desaturated olive that is hard to place at a
    % glance as either green or red.
    t = linspace(0, 1, nv + 1).';
    t(ceil((nv + 1)/2)) = [];
else
    % Odd number of lines: no exact midpoint to drop.
    t = linspace(0, 1, nv).';
end

cols = darken * [t, 1 - t, zeros(nv, 1)];

end
