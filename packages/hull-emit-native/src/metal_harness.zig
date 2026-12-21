//! Pure Layer 1 headless Apple Metal (ObjC/C11) runner emitter.
//! Emits a standalone `native_app.m` that compiles emitted `.metal` shaders at runtime via
//! `newLibraryWithSource:`, runs real Metal compute + render passes on Apple Silicon GPU,
//! reads back rendered RGBA8 pixels, executes 1-byte machine transitions, and prints a
//! deterministic JSON parity proof report.

const std = @import("std");
const ir_mod = @import("hull_ir");
const slab_c = @import("native_slab_c.zig");
const scene_c = @import("scene_data_c.zig");

const gpu_scene = ir_mod.gpu_scene;

pub fn emitMetalHarness(
    gpa: std.mem.Allocator,
    ir: *const ir_mod.IrModule,
    metal_src: []const u8,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, 8192);

    try slab_c.emitNativeCDefs(gpa, &out, ir);
    try scene_c.emitEmbeddedMsl(gpa, &out, metal_src);
    try scene_c.emitSceneGeometry(gpa, &out, ir);
    try scene_c.emitSlabSeed(gpa, &out, ir);
    try scene_c.emitCpuSdfFallback(gpa, &out);
    try emitMetalRunner(gpa, &out, ir.gpu_features, metal_src.len > 0);
    try emitMainFn(gpa, &out);

    return out.toOwnedSlice(gpa);
}

fn emitMetalRunner(gpa: std.mem.Allocator, out: *std.ArrayList(u8), feat: gpu_scene.GpuFeatures, has_msl: bool) !void {
    try out.appendSlice(gpa,
        \\#if defined(__APPLE__) && defined(__OBJC__)
        \\#import <Foundation/Foundation.h>
        \\#import <Metal/Metal.h>
        \\
        \\SLAB_UNUSED static id<MTLRenderPipelineState> slab_make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* vs, NSString* fs) {
        \\    id<MTLFunction> vf = [lib newFunctionWithName:vs], ff = [lib newFunctionWithName:fs];
        \\    if (!vf || !ff) return nil;
        \\    MTLRenderPipelineDescriptor* d = [[MTLRenderPipelineDescriptor alloc] init];
        \\    d.vertexFunction = vf; d.fragmentFunction = ff;
        \\    d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        \\    d.colorAttachments[0].blendingEnabled = YES;
        \\    d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorOne;
        \\    d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        \\    d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
        \\    d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        \\    NSError* err = nil;
        \\    return [dev newRenderPipelineStateWithDescriptor:d error:&err];
        \\}
        \\
        \\static SlabRenderProof slab_render_metal(const SlabSceneU* u, const SlabProof* sp) {
        \\    @autoreleasepool {
        \\        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        \\        if (!dev) return slab_render_cpu_sdf(u);
        \\        static char dev_name[128];
        \\        const char* raw_dn = [[dev name] UTF8String];
        \\        snprintf(dev_name, sizeof(dev_name), "%s", raw_dn ? raw_dn : "unknown");
        \\        SlabRenderProof rp = { "native-metal", dev_name, 0, 0, 0, 0 };
        \\
    );
    if (!has_msl) {
        try out.appendSlice(gpa, "        (void)sp; (void)slab_make_pso;\n        return rp;\n    }\n}\n#else\nstatic SlabRenderProof slab_render_metal(const SlabSceneU* u, const SlabProof* sp) { (void)sp; return slab_render_cpu_sdf(u); }\n#endif\n\n");
        return;
    }
    try out.appendSlice(gpa,
        \\        NSError* err = nil;
        \\        NSString* src = [NSString stringWithUTF8String:SLAB_MSL_SRC];
        \\        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        \\        if (!lib) {
        \\            rp.msl_errors = 1;
        \\            fprintf(stderr, "MSL compile error: %s\n", [[err localizedDescription] UTF8String]);
        \\            return rp;
        \\        }
        \\        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:SLAB_WIDTH height:SLAB_HEIGHT mipmapped:NO];
        \\        td.usage = MTLTextureUsageRenderTarget;
        \\        td.storageMode = MTLStorageModeShared;
        \\        id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
        \\        id<MTLBuffer> uBuf = [dev newBufferWithBytes:u length:sizeof(SlabSceneU) options:MTLResourceStorageModeShared];
        \\        id<MTLCommandQueue> q = [dev newCommandQueue];
        \\        id<MTLCommandBuffer> cb = [q commandBuffer];
        \\        if (!tex || !uBuf || !q || !cb) { rp.msl_errors = 1; return rp; }
        \\
    );

    if (feat.uses_path) {
        try out.appendSlice(gpa,
            \\        id<MTLBuffer> bBuf = [dev newBufferWithLength:(size_t)SLAB_PATH_BUCKETS * sizeof(SlabBucket) options:MTLResourceStorageModeShared];
            \\        size_t sBytes = (sp->sample_count > 0 ? (size_t)sp->sample_count : 1u) * sizeof(float);
            \\        id<MTLBuffer> sBuf = sp->sample_count > 0
            \\            ? [dev newBufferWithBytes:sp->samples length:sBytes options:MTLResourceStorageModeShared]
            \\            : [dev newBufferWithLength:sBytes options:MTLResourceStorageModeShared];
            \\        if (!bBuf || !sBuf) { rp.msl_errors = 1; return rp; }
            \\
        );
        if (feat.uses_compute_minmax or feat.uses_compute_bin) {
            const kname = if (feat.uses_compute_minmax) "decimate_minmax" else "decimate_bin";
            try slab_c.appendFmt(gpa, out,
                \\        id<MTLFunction> kf = [lib newFunctionWithName:@"{s}"];
                \\        id<MTLComputePipelineState> cps = kf ? [dev newComputePipelineStateWithFunction:kf error:&err] : nil;
                \\        if (cps) {{
                \\            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                \\            [ce setComputePipelineState:cps];
                \\            [ce setBuffer:uBuf offset:0 atIndex:0];
                \\            [ce setBuffer:sBuf offset:0 atIndex:1];
                \\            [ce setBuffer:bBuf offset:0 atIndex:2];
                \\            MTLSize tg = MTLSizeMake(64, 1, 1);
                \\            MTLSize grid = MTLSizeMake(((SLAB_PATH_BUCKETS + 63u) / 64u) * 64u, 1, 1);
                \\            [ce dispatchThreads:grid threadsPerThreadgroup:tg];
                \\            [ce endEncoding];
                \\        }} else {{ rp.msl_errors = 1; }}
                \\
            , .{kname});
        } else {
            try out.appendSlice(gpa,
                \\        SlabBucket* bk = (SlabBucket*)[bBuf contents];
                \\        for (uint32_t i = 0; i < SLAB_PATH_BUCKETS; i++) {
                \\            float v = sp->sample_count > 0 ? sp->samples[i % sp->sample_count] : 0.0f;
                \\            bk[i] = (SlabBucket){ v, v, v, v };
                \\        }
                \\
            );
        }
    } else {
        try out.appendSlice(gpa, "        (void)sp;\n");
    }

    try out.appendSlice(gpa,
        \\        MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        \\        rpd.colorAttachments[0].texture = tex;
        \\        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        \\        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        \\        const float* bg = SLAB_THEME_LIGHT.bg;
        \\        rpd.colorAttachments[0].clearColor = MTLClearColorMake(bg[0], bg[1], bg[2], bg[3] > 0.0f ? bg[3] : 1.0);
        \\        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpd];
        \\        [re setVertexBuffer:uBuf offset:0 atIndex:0];
        \\        [re setFragmentBuffer:uBuf offset:0 atIndex:0];
        \\
    );

    if (feat.uses_path) {
        try out.appendSlice(gpa,
            \\        id<MTLRenderPipelineState> pPath = slab_make_pso(dev, lib, @"vs_path", @"fs_path");
            \\        if (pPath && SLAB_PATH_BUCKETS >= 2u) {
            \\            [re setRenderPipelineState:pPath];
            \\            [re setVertexBuffer:bBuf offset:0 atIndex:3];
            \\            [re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:SLAB_PATH_BUCKETS - 1u];
            \\            rp.marks_drawn += 1u;
            \\        }
            \\
        );
    }
    if (feat.uses_rect) {
        try out.appendSlice(gpa,
            \\        id<MTLRenderPipelineState> pRect = slab_make_pso(dev, lib, @"vs_sdf_rect", @"fs_sdf_rect");
            \\        if (pRect && SLAB_RECT_COUNT > 0u) {
            \\            id<MTLBuffer> rBuf = [dev newBufferWithBytes:SLAB_RECTS length:sizeof(SLAB_RECTS) options:MTLResourceStorageModeShared];
            \\            [re setRenderPipelineState:pRect];
            \\            [re setVertexBuffer:rBuf offset:0 atIndex:4];
            \\            [re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:SLAB_RECT_COUNT];
            \\            rp.marks_drawn += SLAB_RECT_COUNT;
            \\        }
            \\
        );
    }
    if (feat.uses_segment) {
        try out.appendSlice(gpa,
            \\        id<MTLRenderPipelineState> pSeg = slab_make_pso(dev, lib, @"vs_segment", @"fs_segment");
            \\        if (pSeg && SLAB_SEG_COUNT > 0u) {
            \\            id<MTLBuffer> gBuf = [dev newBufferWithBytes:SLAB_SEGS length:sizeof(SLAB_SEGS) options:MTLResourceStorageModeShared];
            \\            [re setRenderPipelineState:pSeg];
            \\            [re setVertexBuffer:gBuf offset:0 atIndex:5];
            \\            [re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:SLAB_SEG_COUNT];
            \\            rp.marks_drawn += SLAB_SEG_COUNT;
            \\        }
            \\
        );
    }
    if (feat.uses_circle) {
        try out.appendSlice(gpa,
            \\        id<MTLRenderPipelineState> pCirc = slab_make_pso(dev, lib, @"vs_circle", @"fs_circle");
            \\        if (pCirc && SLAB_CIRC_COUNT > 0u) {
            \\            id<MTLBuffer> cBuf = [dev newBufferWithBytes:SLAB_CIRCS length:sizeof(SLAB_CIRCS) options:MTLResourceStorageModeShared];
            \\            [re setRenderPipelineState:pCirc];
            \\            [re setVertexBuffer:cBuf offset:0 atIndex:6];
            \\            [re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:SLAB_CIRC_COUNT];
            \\            rp.marks_drawn += SLAB_CIRC_COUNT;
            \\        }
            \\
        );
    }
    if (feat.uses_arc) {
        try out.appendSlice(gpa,
            \\        id<MTLRenderPipelineState> pArc = slab_make_pso(dev, lib, @"vs_arc", @"fs_arc");
            \\        if (pArc && SLAB_ARC_COUNT > 0u) {
            \\            id<MTLBuffer> aBuf = [dev newBufferWithBytes:SLAB_ARCS length:sizeof(SLAB_ARCS) options:MTLResourceStorageModeShared];
            \\            [re setRenderPipelineState:pArc];
            \\            [re setVertexBuffer:aBuf offset:0 atIndex:7];
            \\            [re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:SLAB_ARC_COUNT];
            \\            rp.marks_drawn += SLAB_ARC_COUNT;
            \\        }
            \\
        );
    }

    try out.appendSlice(gpa,
        \\        [re endEncoding];
        \\        [cb commit];
        \\        [cb waitUntilCompleted];
        \\        size_t sz = (size_t)SLAB_WIDTH * SLAB_HEIGHT * 4;
        \\        uint8_t* px = (uint8_t*)calloc(1, sz);
        \\        if (!px) { rp.msl_errors = 1; return rp; }
        \\        [tex getBytes:px bytesPerRow:SLAB_WIDTH * 4 fromRegion:MTLRegionMake2D(0, 0, SLAB_WIDTH, SLAB_HEIGHT) mipmapLevel:0];
        \\        rp.non_bg_pixels = slab_count_non_bg(px, bg);
        \\        rp.fb_hash = slab_fnv1a64(px, sz);
        \\        free(px);
        \\        return rp;
        \\    }
        \\}
        \\#else
        \\static SlabRenderProof slab_render_metal(const SlabSceneU* u, const SlabProof* sp) { (void)sp; return slab_render_cpu_sdf(u); }
        \\#endif
        \\
        \\
    );
}

fn emitMainFn(gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
    try out.appendSlice(gpa,
        \\static void slab_print_json_str(const char* s) {
        \\    putchar('"');
        \\    if (s) {
        \\        for (const unsigned char* p = (const unsigned char*)s; *p; p++) {
        \\            if (*p == '"') fputs("\\\"", stdout);
        \\            else if (*p == '\\') fputs("\\\\", stdout);
        \\            else if (*p == '\n') fputs("\\n", stdout);
        \\            else if (*p == '\r') fputs("\\r", stdout);
        \\            else if (*p == '\t') fputs("\\t", stdout);
        \\            else if (*p < 0x20 || *p == 0x7f) printf("\\u%04x", (unsigned)*p);
        \\            else putchar(*p);
        \\        }
        \\    }
        \\    putchar('"');
        \\}
        \\
        \\static void slab_print_f4(const float c[4]) {
        \\    printf("[%.6f,%.6f,%.6f,%.6f]", c[0], c[1], c[2], c[3]);
        \\}
        \\
        \\int main(void) {
        \\    SlabProof sp = slab_seed();
        \\    SlabSceneU u = slab_make_scene_u(sp.sample_count, sp.ring_mask);
        \\    SlabRenderProof rp = slab_render_metal(&u, &sp);
        \\    printf("{\"surface\":"); slab_print_json_str(rp.surface);
        \\    printf(",\"device\":"); slab_print_json_str(rp.device);
        \\    printf(",\"msl_errors\":%u,\"width\":%u,\"height\":%u,\"non_bg_pixels\":%u,\"marks_drawn\":%u,\"framebuffer_hash\":\"%016llx\",\"slab_hash\":\"%016llx\",\"hull_bytes\":%u,\"machine_trace\":[",
        \\        rp.msl_errors, SLAB_WIDTH, SLAB_HEIGHT, rp.non_bg_pixels, rp.marks_drawn,
        \\        (unsigned long long)rp.fb_hash, (unsigned long long)sp.hash, sp.bytes);
        \\#if SLAB_MACHINE_COUNT > 0
        \\    bool first_step = true;
        \\    for (uint32_t mi = 0; mi < SLAB_MACHINE_COUNT; mi++) {
        \\        slab_machine_reset(mi);
        \\        const SlabMachineDesc* d = &SLAB_MACHINES[mi];
        \\        if (d->state_count == 0u || d->event_count == 0u) continue;
        \\        uint32_t passes = d->event_count < 3u ? d->event_count : 3u;
        \\        for (uint32_t pass = 0; pass < passes; pass++) {
        \\            for (uint32_t k = 0; k < d->event_count; k++) {
        \\                uint32_t ei = (k + pass) % d->event_count;
        \\                uint8_t prev = slab_m_state[mi];
        \\                bool ok = slab_machine_send(mi, ei);
        \\                uint8_t cur = slab_m_state[mi];
        \\                if (!first_step) putchar(',');
        \\                first_step = false;
        \\                printf("{\"machine\":"); slab_print_json_str(d->name);
        \\                printf(",\"event\":"); slab_print_json_str(d->events[ei]);
        \\                printf(",\"from\":"); slab_print_json_str(d->states[prev]);
        \\                printf(",\"to\":"); slab_print_json_str(d->states[cur]);
        \\                printf(",\"ordinal\":%u,\"accepted\":%s}", (unsigned)cur, ok ? "true" : "false");
        \\            }
        \\        }
        \\    }
        \\#endif
        \\    printf("],\"theme_light_bg\":"); slab_print_f4(SLAB_THEME_LIGHT.bg);
        \\    printf(",\"theme_dark_bg\":"); slab_print_f4(SLAB_THEME_DARK.bg);
        \\    printf(",\"theme_light_primary\":"); slab_print_f4(SLAB_THEME_LIGHT.primary);
        \\    printf(",\"theme_dark_primary\":"); slab_print_f4(SLAB_THEME_DARK.primary);
        \\    printf("}\n");
        \\    if (sp.slab_mem) free(sp.slab_mem);
        \\    return rp.msl_errors == 0 ? 0 : 1;
        \\}
        \\
    );
}
