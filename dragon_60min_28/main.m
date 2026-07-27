close all
clear all
addpath('./util');
load('dragon_60min.mat');
crop = 512;
scene = con_Sig(:,1:crop);
scene = reshape(scene,64,64,512);
N = size(scene,1);                % pixel number of x,y
bin = size(scene,3);              % pixel number of time or z axis
samp = 28; 
mask = definemask(N,samp); 
mask = reshape(mask,[1,N,N]);
mask = repmat(mask,[512 1 1]);
meas = permute(scene,[3 1 2]); 
meas = meas/max(meas(:));meas = bound(meas);
tau0(:,:,:) = meas(:,:,:).*gather(mask(:,:,:));
%% parameter settings
wall_size = 2;
width = wall_size / 2;
bin_resolution = 32e-12;
c = 3*10^8;
[mtx,mtxi] = resamplingOperator(bin);
mtx = full(mtx);
mtxi = full(mtxi); 
psf = definePsf(N,width,bin,bin_resolution,c);
grid_z = repmat(linspace(0,1,bin)',[1 N N]);
tau0 = tau0.*(grid_z .^2);
gamma=8e-6*sum(tau0(:));
rho=25;lambda_I=1;lambda_D=1;lambda=0.07;r1=0.1;r2=2;r3=20;eta=1e-5;
tau0 = gpuArray(single(tau0));
mask = gpuArray(single(mask)); 
mtx = gpuArray(single(mtx));
mtxi = gpuArray(single(mtxi));
psf = gpuArray(single(psf));
%% Reconstruction
t1=clock;
u_init_value=u_init(tau0,psf,mask,mtx,mtxi,gamma);
u = NLOS_Reconstruction(psf,mask,mtx,mtxi,tau0,u_init_value,lambda_I,lambda_D,gamma,lambda,rho,r1,r2,r3,eta);
u = reshape(gather(mtxi)*u(:,:),[bin N N]);
u = u.*(grid_z.^0.5);
t2=clock;
t=etime(t2,t1);
ug = smooth3(u,'g');
[psnr, ssim] = computepsnr(ug)
figure(3);imshow(resizem(squeeze(max(ug,[],1)),[256,256]),[]);
%%
function u = bound(u)
u(u > 1) = 1;
u(u < 0) = 0;
end

function mask = definemask(N,samp)
    xx = linspace(1,N,samp);
    yy = linspace(1,N,samp);
    mask = zeros(N,N); 
    for i = 1:samp
        for j = 1:samp
            mask(round(xx),round(yy)) = 1;
        end
    end
end

function [mtx,mtxi] = resamplingOperator(M)   % refer to lct reconstruction
 % Local function that defines resampling operators
     mtx = sparse([],[],[],M.^2,M,M.^2);
     
     x = 1:M.^2;
     mtx(sub2ind(size(mtx),x,ceil(sqrt(x)))) = 1;
     mtx  = spdiags(1./sqrt(x)',0,M.^2,M.^2)*mtx;
     mtxi = mtx';
     
     K = log(M)./log(2);
     for k = 1:round(K)
          mtx  = 0.5.*(mtx(1:2:end,:)  + mtx(2:2:end,:));
          mtxi = 0.5.*(mtxi(:,1:2:end) + mtxi(:,2:2:end));
     end   
end

function psf = definePsf(N,width,bin,timeRes,c)     % refer to lct reconstruction
    linexy = linspace(-2*width,2*width,2*N-1);            % linspace of scan range
    range = (bin*timeRes*c/2)^2;                    % total range of t^2 domain: bin^2*timeRes^2
    gridrange = bin*(timeRes*c/2)^2;                % one grid in t^2 domain: bin*timeRes^2
    [xx,yy,squarez] = meshgrid(linexy,linexy,0:gridrange:range);
    blur = abs((xx).^2+(yy).^2-squarez+0.0000001);
    blur = double(blur == repmat(min(blur,[],3),[ 1 1 bin+1 ]));
    blur = blur(:,:,1:bin);                               % generate light-cone
    psf = zeros(2*N-1,2*N-1,2*bin); 
    psf(:,:,bin+1:2*bin) = blur;                          % place it at center
end

