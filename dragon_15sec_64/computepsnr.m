function [ps,ss]=computepsnr(ug)
u=ug;
u=single(u);
[ps,ss]=psnr1(u);

function [ps,ss] = psnr1(vol)  
    x = vol;
    x = x/max(x(:));
    x1 = squeeze(max(abs(x),[],1));
    data=load('dragon_oracle.mat');
    phasor=data.phasor;
    xref = single(phasor);
    xref = xref/max(xref(:));
    xref1 = squeeze(max(abs(xref),[],1));
    ps = psnr(x1,xref1);
    ss = ssim(x1,xref1);
end
end