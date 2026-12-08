"""Instructor solutions: Filters, Gradients, DoG, HOG, SIFT.
Run:  python solutions.py image.jpg
"""
import sys, time
import numpy as np, cv2
from skimage.feature import hog

# ------------------------------------------------------------------ setup
path = sys.argv[1] if len(sys.argv) > 1 else "image.jpg"
bgr = cv2.imread(path)
assert bgr is not None, "image not found"
h, w = bgr.shape[:2]
s = 512 / max(h, w)
if s < 1:
    bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
print("image", gray.shape, gray.dtype)

def valid_filter(a, k):
    """Correlation, no padding (a loop version)."""
    a = a.astype(float); kh, kw = k.shape
    out = np.zeros((a.shape[0]-kh+1, a.shape[1]-kw+1))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = np.sum(a[i:i+kh, j:j+kw] * k)
    return out

# ================================================================ 1 FILTERS
print("\n== F1 mean filter patch")
P = np.array([[10,10,10,10,10],[10,50,50,50,10],[10,50,90,50,10],
              [10,50,50,50,10],[10,10,10,10,10]])
mean3 = np.ones((3,3))/9
o = valid_filter(P, mean3); print(np.round(o,2))
ref = cv2.filter2D(P.astype(float), -1, mean3, borderType=cv2.BORDER_REFLECT_101)[1:-1,1:-1]
print("max diff vs OpenCV", np.abs(o-ref).max())
for n in (5, 7):
    print(f"k={n}: valid {480-n+1}x{640-n+1}, pad each side {(n-1)//2}")

print("\n== F2 dust speck / 1D edge")
D = np.array([[12,14,13],[15,255,16],[14,13,12]])
print("mean", D.mean().round(2), "median", np.median(D))
row = np.array([0,0,0,0,90,90,90,90], float)
for n in (3, 5):
    out = np.convolve(row, np.ones(n)/n, mode="valid")
    print(n, np.round(out,1), "max jump", np.abs(np.diff(out)).max().round(1))

print("\n== F3 Gaussian separable")
g = np.array([1,4,6,4,1])/16.0
G = np.outer(g, g)
print("centre", G[2,2]*256, "/256  corner", G[0,0]*256, "/256  sum", G.sum())
M, N = 480, 640
print("mults 2D", M*N*25, "two-pass", M*N*10, "ratio", 25/10)
big = cv2.resize(gray, (640, 480)).astype(np.float64)
t = time.perf_counter(); a = cv2.filter2D(big, -1, G); t1 = time.perf_counter()-t
t = time.perf_counter(); b = cv2.sepFilter2D(big, -1, g.reshape(1,-1), g.reshape(-1,1)); t2 = time.perf_counter()-t
print("max diff", np.abs(a-b).max(), "times", round(t1*1e3,2), round(t2*1e3,2), "ms")

print("\n== F4 borders")
flat = np.full((6,6), 200, np.uint8)
z = cv2.filter2D(flat, -1, mean3, borderType=cv2.BORDER_CONSTANT)
print(z)
print("corner", z[0,0], "edge", z[0,2])
for name, m in [("CONSTANT",cv2.BORDER_CONSTANT),("REPLICATE",cv2.BORDER_REPLICATE),
                ("REFLECT_101",cv2.BORDER_REFLECT_101)]:
    print(name, cv2.filter2D(flat, -1, mean3, borderType=m)[0,0])

print("\n== F5 Laplacian sharpen")
lap = np.array([[0,1,0],[1,-4,1],[0,1,0]], float)
F = np.full((3,3),10.); S = F.copy(); S[1,1] = 50
lf = np.sum(F*lap); ls = np.sum(S*lap)
print("lap F", lf, "lap S", ls, "sharpened S", np.clip(50-ls,0,255))
L = cv2.Laplacian(gray.astype(np.float64), cv2.CV_64F, ksize=1)
sharp = np.clip(gray - L, 0, 255).astype(np.uint8)
print("Laplacian variance original", cv2.Laplacian(gray, cv2.CV_64F).var().round(1),
      "sharpened", cv2.Laplacian(sharp, cv2.CV_64F).var().round(1))

# ============================================================== 2 GRADIENTS
print("\n== G1 Sobel patches")
gx = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], float); gy = gx.T.copy()*1  # [-1 -2 -1;0 0 0;1 2 1]
gy = np.array([[-1,-2,-1],[0,0,0],[1,2,1]], float)
P1 = np.array([[10,10,200]]*3, float); P2 = np.array([[10,10,10],[10,10,10],[200,200,200]], float)
for n, p in [("P1",P1),("P2",P2)]:
    a, b = np.sum(p*gx), np.sum(p*gy)
    print(n, "Gx", a, "Gy", b, "mag", np.hypot(a,b), "angle", np.degrees(np.arctan2(b,a)))

print("\n== G2 magnitude & orientation on image")
g64 = gray.astype(np.float64)
Gx = cv2.Sobel(g64, cv2.CV_64F, 1, 0, ksize=3); Gy = cv2.Sobel(g64, cv2.CV_64F, 0, 1, ksize=3)
mag = np.hypot(Gx, Gy); ang = np.degrees(np.arctan2(Gy, Gx)) % 180
print("max mag", mag.max().round(1), "mean", mag.mean().round(1))
top = np.unravel_index(np.argmax(mag), mag.shape); print("strongest at", top, "angle", ang[top].round(1))
hist, _ = np.histogram(ang, bins=9, range=(0,180), weights=mag); print("orientation hist", np.round(hist/hist.sum(),3))
print("dominant bin", hist.argmax()*20, "-", hist.argmax()*20+20)
for sg in (0, 1, 2, 4):
    b = gray if sg == 0 else cv2.GaussianBlur(gray, (0,0), sg)
    m = np.hypot(cv2.Sobel(b.astype(float), cv2.CV_64F,1,0), cv2.Sobel(b.astype(float), cv2.CV_64F,0,1))
    print("sigma", sg, "mean grad", m.mean().round(2))

print("\n== G3 Canny")
for lo, hi in [(50,150),(100,200)]:
    for blur in (False, True):
        x = cv2.GaussianBlur(gray,(5,5),1.4) if blur else gray
        print((lo,hi), "blur" if blur else "raw ", int((cv2.Canny(x,lo,hi)>0).sum()))

# ================================================================== 3 DoG
print("\n== D1 DoG vs LoG")
def gk(sig):
    r = int(np.ceil(4*sig)); x = np.arange(-r, r+1)
    g1 = np.exp(-x**2/(2*sig**2)); g1 /= g1.sum(); return np.outer(g1, g1)
sig = 2.0; k = 1.6
n = 33
def pad_to(a, n):
    p = (n-a.shape[0])//2; return np.pad(a, p)
dog_k = pad_to(gk(k*sig), n) - pad_to(gk(sig), n)
xx, yy = np.meshgrid(np.arange(-16,17), np.arange(-16,17)); r2 = xx**2+yy**2
log_k = ((r2 - 2*sig**2)/sig**4) * np.exp(-r2/(2*sig**2)) / (2*np.pi*sig**2)
c = np.corrcoef(dog_k.ravel(), log_k.ravel())[0,1]
print("DoG kernel sum", dog_k.sum().round(8), "corr with LoG", c.round(4))
print("centre value DoG", dog_k[16,16].round(5), "(negative -> dark-centre sign: DoG = G(k s) - G(s))")

print("\n== D2 DoG on image")
dog = cv2.GaussianBlur(g64,(0,0),k*sig) - cv2.GaussianBlur(g64,(0,0),sig)
print("DoG range", dog.min().round(1), dog.max().round(1), "mean", dog.mean().round(3))
zc = ((np.sign(dog[:,1:]) != np.sign(dog[:,:-1]))[:-1,:] | (np.sign(dog[1:,:]) != np.sign(dog[:-1,:]))[:,:-1])
strong = zc & (np.abs(dog[:-1,:-1]) > 1.0)
print("zero crossings", int(zc.sum()), "strong ones", int(strong.sum()))

print("\n== D3 scale space extrema")
sigmas = [1.6*2**(i/3) for i in range(6)]
gs = [cv2.GaussianBlur(g64,(0,0),sg) for sg in sigmas]
dogs = np.stack([gs[i+1]-gs[i] for i in range(5)])
ext = []
for i in range(1,4):
    cube = dogs[i-1:i+2]
    c = dogs[i]
    mx = cv2.dilate(cube.max(axis=0), np.ones((3,3))) if False else None
    from scipy.ndimage import maximum_filter, minimum_filter
    mxf = maximum_filter(cube, size=(3,3,3))[1]; mnf = minimum_filter(cube, size=(3,3,3))[1]
    isx = ((c == mxf) | (c == mnf)) & (np.abs(c) > 0.03*255*0.5)
    ext.append(int(isx.sum()))
print("sigmas", np.round(sigmas,2)); print("extrema per DoG level", ext)
y0, x0 = np.unravel_index(np.argmax(np.abs(dogs[1])), dogs[1].shape)
print("response at (%d,%d) across DoG levels" % (y0,x0), np.round(dogs[:,y0,x0],2))

# ================================================================== 4 HOG
print("\n== H1 one cell by hand")
cell = gray[100:108, 100:108].astype(float)
dx = np.zeros_like(cell); dy = np.zeros_like(cell)
dx[:,1:-1] = cell[:,2:] - cell[:,:-2]; dy[1:-1,:] = cell[2:,:] - cell[:-2,:]
m = np.hypot(dx, dy); a = np.degrees(np.arctan2(dy, dx)) % 180
bins = np.zeros(9); bw = 20
for mi, ai in zip(m.ravel(), a.ravel()):
    pos = ai/bw - 0.5; b0 = int(np.floor(pos)) % 9; b1 = (b0+1) % 9; f = pos-np.floor(pos)
    bins[b0] += mi*(1-f); bins[b1] += mi*f
print("9-bin hist", np.round(bins,1), "peak bin", bins.argmax())

print("\n== H2 skimage HOG")
img128 = cv2.resize(gray, (128, 256))
fd, vis = hog(img128, orientations=9, pixels_per_cell=(8,8), cells_per_block=(2,2),
              block_norm="L2-Hys", visualize=True)
print("descriptor length", fd.size, "expected", (128//8-1)*(256//8-1)*2*2*9)
for ppc in (8, 16, 32):
    print("ppc", ppc, "len", hog(img128, pixels_per_cell=(ppc,ppc), cells_per_block=(2,2)).size)

print("\n== H3 invariance")
def cos(u, v): return float(u@v/(np.linalg.norm(u)*np.linalg.norm(v)))
bright = np.clip(img128.astype(float)*0.5, 0, 255).astype(np.uint8)
shift = np.roll(img128, 4, axis=1)
rot = cv2.warpAffine(img128, cv2.getRotationMatrix2D((64,128), 30, 1), (128,256))
fdb = hog(bright, block_norm="L2-Hys"); fds = hog(shift, block_norm="L2-Hys"); fdr = hog(rot, block_norm="L2-Hys")
f0 = hog(img128, block_norm="L2-Hys")
print("cos: contrast x0.5", round(cos(f0,fdb),4), " shift 4px", round(cos(f0,fds),4), " rotate 30", round(cos(f0,fdr),4))

print("\n== H4 detector sliding window")
svm = cv2.HOGDescriptor()
print("OpenCV HOG default winSize", svm.winSize, "descriptor", svm.getDescriptorSize())
svm.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
rects, wts = svm.detectMultiScale(bgr, winStride=(8,8), padding=(8,8), scale=1.05)
print("people windows", len(rects))

# ================================================================= 5 SIFT
print("\n== S1 keypoints")
sift = cv2.SIFT_create()
kp, des = sift.detectAndCompute(gray, None)
print("keypoints", len(kp), "descriptor shape", des.shape, "dtype", des.dtype)
oct_ = [((k_.octave & 255) - 256 if (k_.octave & 255) >= 128 else (k_.octave & 255)) for k_ in kp]
print("octave counts (octave -1 is the up-sampled image)", dict(zip(*np.unique(oct_, return_counts=True))))
sizes = np.array([k_.size for k_ in kp]); print("size min/median/max", sizes.min().round(1), np.median(sizes).round(1), sizes.max().round(1))
for ct in (0.02, 0.04, 0.08):
    print("contrastThreshold", ct, len(cv2.SIFT_create(contrastThreshold=ct).detect(gray,None)))
for et in (5, 10, 20):
    print("edgeThreshold", et, len(cv2.SIFT_create(edgeThreshold=et).detect(gray,None)))

print("\n== S2 matching under similarity transform")
H0, W0 = gray.shape
M = cv2.getRotationMatrix2D((W0/2,H0/2), 30, 0.7)
warp = cv2.warpAffine(gray, M, (W0,H0))
warp = np.clip(warp.astype(float)*0.8+20, 0, 255).astype(np.uint8)
kp2, des2 = sift.detectAndCompute(warp, None)
bf = cv2.BFMatcher(cv2.NORM_L2)
raw = bf.knnMatch(des, des2, k=2)
good = [m for m,n in raw if m.distance < 0.75*n.distance]
print("raw", len(raw), "after ratio test", len(good))
src = np.float32([kp[m.queryIdx].pt for m in good]); dst = np.float32([kp2[m.trainIdx].pt for m in good])
Hm, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
print("RANSAC inliers", int(mask.sum()), "inlier ratio", round(mask.sum()/len(good),3))
sc = np.sqrt(abs(np.linalg.det(Hm[:2,:2]))); rot_est = np.degrees(np.arctan2(Hm[1,0], Hm[0,0]))
print("estimated scale", round(sc,3), "rotation", round(rot_est,1), "(true scale 0.7, rotation -30 in image axes)")
print("\n== S3 ratio-test sweep")
for r in (0.6, 0.75, 0.9):
    gd = [m for m,n in raw if m.distance < r*n.distance]
    if len(gd) >= 4:
        s_ = np.float32([kp[m.queryIdx].pt for m in gd]); d_ = np.float32([kp2[m.trainIdx].pt for m in gd])
        _, mk = cv2.findHomography(s_, d_, cv2.RANSAC, 3.0); print(r, len(gd), int(mk.sum()), round(mk.sum()/len(gd),3))
print("\n== S4 HOG vs SIFT under 30 deg rotation: HOG cosine", round(cos(f0,fdr),3), "| SIFT inliers", int(mask.sum()))
