#include "dl2_pipeline.h"
#include "gemm_bench.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static bool writePpm(const std::string& path, const uint8_t* rgb, int w, int h) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f << "P6\n" << w << " " << h << "\n255\n";
    f.write(reinterpret_cast<const char*>(rgb), (std::streamsize)w * h * 3);
    return f.good();
}

static bool readPpm(const std::string& path, dl2::RefImageRgb& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::string magic;
    int maxv = 0;
    f >> magic >> out.width >> out.height >> maxv;
    f.get(); // consume single whitespace
    if (magic != "P6" || out.width <= 0 || out.height <= 0) return false;
    out.rgb.resize((size_t)out.width * out.height * 3);
    f.read(reinterpret_cast<char*>(out.rgb.data()), (std::streamsize)out.rgb.size());
    return f.good();
}

int main(int argc, char** argv) {
    std::string model_dir = "models_asft";
    std::string prompt = "A cute shiba inu wearing a red scarf in snowy Kyoto, cinematic photography";
    std::string out_path = "out.ppm";
    int width = 512, height = 512, steps = 4, backend = 1, threads = 8, dit_prec = 0;
    uint64_t seed = 42;
    std::vector<std::string> ref_paths;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--models" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--width" && i + 1 < argc) width = std::atoi(argv[++i]);
        else if (a == "--height" && i + 1 < argc) height = std::atoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) steps = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--backend" && i + 1 < argc) backend = std::atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--q8") dit_prec = 1;
        else if (a == "--ref" && i + 1 < argc) ref_paths.push_back(argv[++i]);
        else if (a == "--bench") {
            auto info = dl2::detectDeviceEnvironment("");
            printf("%s\n\n%s\n", info.summary.c_str(), dl2::runBackendGemmBenchmark("", 256, 1152, 1152).c_str());
            return 0;
        }
    }

    dl2::DreamLite2Pipeline pipe;
    if (!pipe.load(model_dir, static_cast<dl2::ComputeBackend>(backend), "", threads, true, dit_prec)) {
        fprintf(stderr, "Failed to load pipeline from %s\n", model_dir.c_str());
        return 1;
    }

    dl2::GenerateParams params;
    params.prompt = prompt;
    params.width = width;
    params.height = height;
    params.steps = steps;
    params.seed = seed;
    for (const auto& rp : ref_paths) {
        dl2::RefImageRgb img;
        if (readPpm(rp, img)) {
            params.ref_images.push_back(std::move(img));
        } else {
            fprintf(stderr, "Failed to read PPM ref image: %s\n", rp.c_str());
            return 1;
        }
    }

    std::vector<uint8_t> rgb;
    int ow = 0, oh = 0;
    dl2::PipelineStats st{};
    bool ok = pipe.generate(params, rgb, ow, oh, &st, [](const std::string& stage, int cur, int tot) {
        printf("\r[%s] %d / %d   ", stage.c_str(), cur, tot);
        fflush(stdout);
    });
    printf("\n");
    if (!ok) {
        fprintf(stderr, "Generation failed!\n");
        return 1;
    }

    writePpm(out_path, rgb.data(), ow, oh);
    printf("Saved %s (%dx%d)\n", out_path.c_str(), ow, oh);
    printf("Timings (%s): TE=%.1fms, VAE_enc=%.1fms, DiT=%.1fms, VAE_dec=%.1fms, Total=%.1fms\n",
           st.backend_name.c_str(), st.te_ms, st.vae_enc_ms, st.dit_ms, st.vae_dec_ms, st.total_ms);
    return 0;
}
