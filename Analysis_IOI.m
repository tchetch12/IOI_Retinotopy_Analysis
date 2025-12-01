%% ========================================================================
%  Analysis_IOI.m
%  Intrinsic Optical Imaging pipeline:
%    1) Normalize data
%    2) Rearrange frames by cycle phase
%    3) PCA + Indicator Function method
%    4) Reconstruct cleaned data
%    5) FFT retinotopy maps (phase + amplitude)
% ========================================================================

%% Parameters
xdim = 204; ydim = 198;
n_pixel = xdim * ydim;

n_frame_total = 400; % Downsized for GitHub (orig 2400)
n_cycle_total = 5; % Downsized cycles (orig 30)
n_frame_per_cycle = n_frame_total / n_cycle_total;

T = 0.1;             % 100 ms sampling
Fs = 1/T;
Cycle = 8;           % stimulus cycle (s)

%% Load data (Data_IOI size is [n_frame_total x pixels])
load Data_IOI

%% Normalize each pixel by its temporal mean
Data_IOI_normalized = zeros(size(Data_IOI));
Data_IOI_mean = mean(Data_IOI,1);
for frame=1:n_frame_total
    Data_IOI_normalized(frame,:) = Data_IOI(frame,:) ./ Data_IOI_mean;
end

%% Rearrange frames by cycle phase
Data_IOI_reaarange = zeros(size(Data_IOI));
for i = 1:n_frame_per_cycle
    dst = (1:n_cycle_total) + (i-1)*n_cycle_total;
    src = i:n_frame_per_cycle:n_frame_total;
    Data_IOI_reaarange(dst,:) = Data_IOI_normalized(src,:);
end

%% PCA + Indicator Function method
[psi, a, ev] = pca(Data_IOI_reaarange);
[phi, rho] = ind(psi, a, ev, n_frame_per_cycle, 4);
Data_IOI_clean = rho * phi';

%% Restore chronological order
Data_IOI_result = zeros(size(Data_IOI));
for i = 1:n_frame_per_cycle
    src = (1:n_cycle_total) + (i-1)*n_cycle_total;
    dst = i:n_frame_per_cycle:n_frame_total;
    Data_IOI_result(dst,:) = Data_IOI_clean(src,:);
end

%% FFT-based retinotopy maps
NFFT = n_frame_per_cycle;
freqs = (0:NFFT-1)*Fs/NFFT;
[~, IDX] = min(abs(freqs - 1/Cycle));

Y = fft(Data_IOI_result, NFFT)/NFFT;
Yabs = 2 * abs(Y(1:NFFT/2,:));

PHASE1 = -angle(Y(IDX,:));
MAG1   = Yabs(IDX,:);

MAG1   = reshape(MAG1,  xdim, ydim).';
PHASE1 = reshape(PHASE1,xdim, ydim).';
