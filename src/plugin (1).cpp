#include <obs-module.h>
#include <obs-frontend-api.h>
#include <QtWidgets>
#include <cmath>
#include <functional>
#include <string>
#include <algorithm>
#include <vector>

OBS_DECLARE_MODULE()

static const char *SHADER = R"FX(
uniform float4x4 ViewProj;
uniform texture2d image;
uniform texture2d curves;
uniform float vignette;
uniform float grain;
uniform float sharpen;
uniform float aberration;
uniform float mono;
uniform float sepia;
uniform float color_noise;
uniform float glow;
uniform float halo;
uniform float time;
uniform float2 texel;

uniform float3 lift;
uniform float3 gamma_adj;
uniform float3 gain;
uniform float3 offset_adj;
uniform float contrast;
uniform float pivot;
uniform float saturation;
uniform float temperature;
uniform float tint;
uniform float shadows;
uniform float highlights;

sampler_state linearSampler {
    Filter   = Linear;
    AddressU = Clamp;
    AddressV = Clamp;
};

struct VertData {
    float4 pos : POSITION;
    float2 uv  : TEXCOORD0;
};

VertData VSMain(VertData v_in)
{
    VertData v_out;
    v_out.pos = mul(float4(v_in.pos.xyz, 1.0), ViewProj);
    v_out.uv  = v_in.uv;
    return v_out;
}

float luma(float3 c)
{
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

float4 PSMain(VertData v_in) : TARGET
{
    float4 src = image.Sample(linearSampler, v_in.uv);
    float3 c = src.rgb;

    /* Aberracion cromatica */
    float2 shift = (v_in.uv - float2(0.5, 0.5)) * aberration * 0.02;
    c.r = image.Sample(linearSampler, v_in.uv + shift).r;
    c.b = image.Sample(linearSampler, v_in.uv - shift).b;

    /* Nitidez */
    float3 around = image.Sample(linearSampler, v_in.uv + float2(texel.x, 0.0)).rgb
                  + image.Sample(linearSampler, v_in.uv - float2(texel.x, 0.0)).rgb
                  + image.Sample(linearSampler, v_in.uv + float2(0.0, texel.y)).rgb
                  + image.Sample(linearSampler, v_in.uv - float2(0.0, texel.y)).rgb;
    c += (src.rgb * 4.0 - around) * sharpen * 0.5;

    /* Balance de blancos */
    c *= float3(1.0 + temperature * 0.2 + tint * 0.1,
                1.0 - tint * 0.2,
                1.0 - temperature * 0.2 + tint * 0.1);

    /* Ruedas primarias: offset, gain, lift, gamma */
    c += offset_adj;
    c *= float3(1.0, 1.0, 1.0) + gain;
    c += lift * (float3(1.0, 1.0, 1.0) - saturate(c));
    c = pow(max(c, float3(0.0, 0.0, 0.0)),
            float3(pow(2.0, -gamma_adj.r), pow(2.0, -gamma_adj.g), pow(2.0, -gamma_adj.b)));

    /* Contraste con pivote */
    c = (c - float3(pivot, pivot, pivot)) * contrast + float3(pivot, pivot, pivot);

    /* Sombras y altas luces */
    float y = saturate(luma(c));
    float s = (1.0 - y) * (1.0 - y);
    float h = y * y;
    float tone = shadows * s * 0.35 + highlights * h * 0.35;
    c += float3(tone, tone, tone);

    /* Saturacion */
    float l = luma(c);
    c = float3(l, l, l) + (c - float3(l, l, l)) * saturation;

    /* Curvas */
    float3 u = saturate(c) * (255.0 / 256.0) + float3(0.5, 0.5, 0.5) / 256.0;
    c.r = curves.Sample(linearSampler, float2(u.r, 0.5)).r;
    c.g = curves.Sample(linearSampler, float2(u.g, 0.5)).g;
    c.b = curves.Sample(linearSampler, float2(u.b, 0.5)).b;

    /* Glow y halo: se muestrean las luces alrededor de cada pixel */
    if (glow > 0.0 || halo > 0.0) {
        float3 light = float3(0.0, 0.0, 0.0);
        for (int i = 0; i < 16; i++) {
            float a = float(i) * 0.3926991;
            float radius = (i % 2 == 0) ? 8.0 : 18.0;
            float2 off = float2(cos(a), sin(a)) * texel * radius;
            float3 sampled = image.Sample(linearSampler, v_in.uv + off).rgb;
            light += sampled * smoothstep(0.6, 1.0, luma(sampled));
        }
        light /= 16.0;
        float3 added = light * glow * 1.5 + float3(1.0, 0.25, 0.1) * luma(light) * halo * 2.0;
        c = c + saturate(added) * (float3(1.0, 1.0, 1.0) - saturate(c));
    }

    /* Blanco y negro, sepia */
    float gray = luma(c);
    c = lerp(c, float3(gray, gray, gray), mono);
    c = lerp(c, saturate(gray * float3(1.2, 1.0, 0.75)), sepia);

    /* Vineta */
    float d = length(v_in.uv - float2(0.5, 0.5)) * 1.414;
    c *= 1.0 - vignette * smoothstep(0.35, 1.0, d);

    /* Grano */
    float noise = frac(sin(dot(v_in.uv + float2(time, time), float2(12.9898, 78.233))) * 43758.5453);
    c += (noise - 0.5) * grain * 0.15;

    /* Ruido de color */
    float2 p = v_in.uv + float2(time, time);
    float3 rnd = float3(frac(sin(dot(p, float2(39.346, 11.135))) * 43758.5453),
                        frac(sin(dot(p, float2(73.156, 52.235))) * 43758.5453),
                        frac(sin(dot(p, float2(26.651, 83.117))) * 43758.5453));
    c += (rnd - float3(0.5, 0.5, 0.5)) * color_noise * 0.2;

    return float4(saturate(c), src.a);
}

technique Draw
{
    pass
    {
        vertex_shader = VSMain(v_in);
        pixel_shader  = PSMain(v_in);
    }
}
)FX";

static const char *ID = "ruedas_color_filter";
static const char *WKEY[4] = {"lift", "gamma", "gain", "offset"};
static const char *UNI[4] = {"lift", "gamma_adj", "gain", "offset_adj"};
static const double RANGE[4] = {0.5, 1.0, 1.0, 0.5};
struct Global { const char *key; const char *title; double min, max, def; };
static const Global GLOBALS[16] = {
    {"contrast", "Contraste", 0, 2, 1}, {"pivot", "Pivote", 0, 1, 0.435},
    {"saturation", "Saturación", 0, 2, 1}, {"temperature", "Temperatura", -1, 1, 0},
    {"tint", "Tinte", -1, 1, 0}, {"shadows", "Sombras", -1, 1, 0},
    {"highlights", "Altas luces", -1, 1, 0},
    /* Efectos: desde el índice 7 */
    {"vignette", "Viñeta", 0, 1, 0}, {"grain", "Grano de película", 0, 1, 0},
    {"sharpen", "Nitidez", 0, 1, 0}, {"aberration", "Aberración cromática", 0, 1, 0},
    {"mono", "Blanco y negro", 0, 1, 0}, {"sepia", "Sepia", 0, 1, 0},
    {"color_noise", "Ruido de color", 0, 1, 0}, {"glow", "Glow (resplandor)", 0, 1, 0},
    {"halo", "Halo rojizo (halation)", 0, 1, 0}};

static const char *CKEY[4] = {"curve_m", "curve_r", "curve_g", "curve_b"};
using Points = std::vector<QPointF>;

static Points parsePoints(const char *text)
{
    Points pts;
    for (const QString &pair : QString::fromUtf8(text).split(';', Qt::SkipEmptyParts)) {
        QStringList v = pair.split(',');
        if (v.size() == 2)
            pts.push_back(QPointF(v[0].toDouble(), v[1].toDouble()));
    }
    if (pts.size() < 2)
        pts = {QPointF(0, 0), QPointF(1, 1)};
    return pts;
}

/* Spline cúbica monótona: suave y sin rebotes */
static double evalCurve(const Points &p, double x)
{
    size_t n = p.size();
    if (x <= p[0].x())
        return p[0].y();
    if (x >= p[n - 1].x())
        return p[n - 1].y();
    size_t i = 0;
    while (x > p[i + 1].x())
        i++;
    auto slope = [&](size_t k) { return (p[k + 1].y() - p[k].y()) / (p[k + 1].x() - p[k].x()); };
    auto tangent = [&](size_t k) {
        if (k == 0)
            return slope(0);
        if (k == n - 1)
            return slope(n - 2);
        double a = slope(k - 1), b = slope(k);
        return a * b <= 0 ? 0.0 : 2 * a * b / (a + b);
    };
    double h = p[i + 1].x() - p[i].x(), t = (x - p[i].x()) / h, t2 = t * t, t3 = t2 * t;
    double y = (2 * t3 - 3 * t2 + 1) * p[i].y() + (t3 - 2 * t2 + t) * h * tangent(i) +
               (-2 * t3 + 3 * t2) * p[i + 1].y() + (t3 - t2) * h * tangent(i + 1);
    return std::clamp(y, 0.0, 1.0);
}

struct Filter {
    gs_texture_t *curves;
    uint8_t table[256 * 4];
    bool dirty;
    obs_source_t *source;
    gs_effect_t *effect;
    vec3 wheel[4];
    float global[16];
    float time;
};

static void update(void *data, obs_data_t *s)
{
    Filter *f = static_cast<Filter *>(data);
    for (int i = 0; i < 4; i++) {
        std::string k = WKEY[i];
        double m = obs_data_get_double(s, (k + "_m").c_str());
        vec3_set(&f->wheel[i], float(m + obs_data_get_double(s, (k + "_r").c_str())),
                 float(m + obs_data_get_double(s, (k + "_g").c_str())),
                 float(m + obs_data_get_double(s, (k + "_b").c_str())));
    }
    for (int i = 0; i < 16; i++)
        f->global[i] = float(obs_data_get_double(s, GLOBALS[i].key));
    Points c[4];
    for (int i = 0; i < 4; i++)
        c[i] = parsePoints(obs_data_get_string(s, CKEY[i]));
    for (int x = 0; x < 256; x++) {
        double m = evalCurve(c[0], x / 255.0);
        for (int ch = 0; ch < 3; ch++)
            f->table[x * 4 + ch] = uint8_t(std::lround(evalCurve(c[ch + 1], m) * 255));
        f->table[x * 4 + 3] = 255;
    }
    f->dirty = true;
}

static void *create(obs_data_t *s, obs_source_t *source)
{
    Filter *f = new Filter();
    f->source = source;
    obs_enter_graphics();
    f->effect = gs_effect_create(SHADER, "ruedas_color", nullptr);
    f->curves = gs_texture_create(256, 1, GS_RGBA, 1, nullptr, GS_DYNAMIC);
    obs_leave_graphics();
    if (!f->effect) {
        obs_enter_graphics();
        gs_texture_destroy(f->curves);
        obs_leave_graphics();
        delete f;
        return nullptr;
    }
    update(f, s);
    return f;
}

static void destroy(void *data)
{
    Filter *f = static_cast<Filter *>(data);
    obs_enter_graphics();
    gs_effect_destroy(f->effect);
    gs_texture_destroy(f->curves);
    obs_leave_graphics();
    delete f;
}

static void render(void *data, gs_effect_t *)
{
    Filter *f = static_cast<Filter *>(data);
    if (!obs_source_process_filter_begin(f->source, GS_RGBA, OBS_NO_DIRECT_RENDERING))
        return;
    if (f->dirty) {
        gs_texture_set_image(f->curves, f->table, 256 * 4, false);
        f->dirty = false;
    }
    obs_source_t *target = obs_filter_get_target(f->source);
    uint32_t w = obs_source_get_base_width(target), h = obs_source_get_base_height(target);
    vec2 texel;
    vec2_set(&texel, w ? 1.0f / float(w) : 0.0f, h ? 1.0f / float(h) : 0.0f);
    gs_effect_set_vec2(gs_effect_get_param_by_name(f->effect, "texel"), &texel);
    f->time = std::fmod(f->time + 0.0137f, 1.0f);
    gs_effect_set_float(gs_effect_get_param_by_name(f->effect, "time"), f->time);
    gs_effect_set_texture(gs_effect_get_param_by_name(f->effect, "curves"), f->curves);
    for (int i = 0; i < 4; i++)
        gs_effect_set_vec3(gs_effect_get_param_by_name(f->effect, UNI[i]), &f->wheel[i]);
    for (int i = 0; i < 16; i++)
        gs_effect_set_float(gs_effect_get_param_by_name(f->effect, GLOBALS[i].key), f->global[i]);
    obs_source_process_filter_end(f->source, f->effect, 0, 0);
}

static void defaults(obs_data_t *s)
{
    for (const Global &g : GLOBALS)
        obs_data_set_default_double(s, g.key, g.def);
}

/* Rueda cromática: x, y entre -1 y 1 */
class Wheel : public QWidget {
public:
    double x = 0, y = 0;
    std::function<void()> changed;
    Wheel() { setFixedSize(140, 140); }

protected:
    void paintEvent(QPaintEvent *) override
    {
        QPainter p(this);
        p.setRenderHint(QPainter::Antialiasing);
        QPointF c(70, 70);
        QConicalGradient hue(c, 90);
        const Qt::GlobalColor col[7] = {Qt::red, Qt::yellow, Qt::green, Qt::cyan,
                                        Qt::blue, Qt::magenta, Qt::red};
        for (int i = 0; i < 7; i++)
            hue.setColorAt(i / 6.0, col[i]);
        p.setPen(Qt::NoPen);
        p.setBrush(hue);
        p.drawEllipse(c, 68, 68);
        QRadialGradient center(c, 68);
        center.setColorAt(0, QColor(80, 82, 86, 255));
        center.setColorAt(0.75, QColor(80, 82, 86, 210));
        center.setColorAt(1, QColor(80, 82, 86, 0));
        p.setBrush(center);
        p.drawEllipse(c, 68, 68);
        p.setBrush(Qt::NoBrush);
        p.setPen(QPen(Qt::white, 2));
        p.drawEllipse(QPointF(70 + x * 64, 70 - y * 64), 5, 5);
    }
    void mousePressEvent(QMouseEvent *e) override { move(e->position()); }
    void mouseMoveEvent(QMouseEvent *e) override { move(e->position()); }
    void mouseDoubleClickEvent(QMouseEvent *) override { set(0, 0); }

private:
    void move(QPointF pos) { set((pos.x() - 70) / 64, (70 - pos.y()) / 64); }
    void set(double nx, double ny)
    {
        double len = std::fmax(1.0, std::hypot(nx, ny));
        x = nx / len;
        y = ny / len;
        update();
        if (changed)
            changed();
    }
};

/* Clic: añadir o arrastrar un punto. Clic derecho: borrarlo. */
class CurveView : public QWidget {
public:
    Points pts = parsePoints("");
    QColor color = Qt::white;
    std::function<void()> changed;
    CurveView() { setFixedSize(260, 260); }

protected:
    void paintEvent(QPaintEvent *) override
    {
        QPainter p(this);
        p.setRenderHint(QPainter::Antialiasing);
        p.fillRect(rect(), QColor(30, 31, 35));
        p.setPen(QColor(70, 72, 78));
        for (int i = 1; i < 4; i++) {
            p.drawLine(i * 65, 0, i * 65, 260);
            p.drawLine(0, i * 65, 260, i * 65);
        }
        p.setPen(QPen(color, 2));
        QPolygonF line;
        for (int i = 0; i <= 128; i++)
            line << toScreen(QPointF(i / 128.0, evalCurve(pts, i / 128.0)));
        p.drawPolyline(line);
        for (const QPointF &pt : pts)
            p.drawEllipse(toScreen(pt), 4, 4);
    }
    void mousePressEvent(QMouseEvent *e) override
    {
        drag = -1;
        for (size_t i = 0; i < pts.size(); i++)
            if (QLineF(toScreen(pts[i]), e->position()).length() < 9)
                drag = int(i);
        if (e->button() == Qt::RightButton) {
            if (drag > 0 && drag < int(pts.size()) - 1) {
                pts.erase(pts.begin() + drag);
                commit();
            }
            drag = -1;
            return;
        }
        if (drag < 0) {
            double x = std::clamp(e->position().x() / 260, 0.0, 1.0);
            size_t i = 0;
            while (i < pts.size() && pts[i].x() < x)
                i++;
            /* No añadir puntos pegados a otro */
            if (i == 0 || i == pts.size() || x - pts[i - 1].x() < 0.02 || pts[i].x() - x < 0.02)
                return;
            pts.insert(pts.begin() + i, QPointF(x, 0));
            drag = int(i);
        }
        mouseMoveEvent(e);
    }
    void mouseMoveEvent(QMouseEvent *e) override
    {
        if (drag < 0 || drag >= int(pts.size()))
            return;
        double x = e->position().x() / 260;
        double y = std::clamp(1 - e->position().y() / 260, 0.0, 1.0);
        if (drag == 0)
            x = 0;
        else if (drag == int(pts.size()) - 1)
            x = 1;
        else
            x = std::clamp(x, pts[drag - 1].x() + 0.01, pts[drag + 1].x() - 0.01);
        pts[drag] = QPointF(x, y);
        commit();
    }
    void mouseReleaseEvent(QMouseEvent *) override { drag = -1; }

private:
    int drag = -1;
    static QPointF toScreen(QPointF q) { return QPointF(q.x() * 260, (1 - q.y()) * 260); }
    void commit()
    {
        update();
        if (changed)
            changed();
    }
};

class Panel : public QWidget {
    QComboBox *channel = new QComboBox;
    CurveView *curve = new CurveView;
    Points stored[4] = {parsePoints(""), parsePoints(""), parsePoints(""), parsePoints("")};
    QComboBox *list = new QComboBox;
    Wheel *wheels[4];
    QSlider *masters[4];
    QSlider *sliders[16];
    bool loading = false;

    obs_source_t *current()
    {
        return obs_get_source_by_uuid(list->currentData().toString().toUtf8().constData());
    }
    void write(const std::string &key, double value)
    {
        obs_source_t *src = loading ? nullptr : current();
        if (!src)
            return;
        obs_data_t *d = obs_data_create();
        obs_data_set_double(d, key.c_str(), value);
        obs_source_update(src, d);
        obs_data_release(d);
        obs_source_release(src);
    }
    void writeWheel(int i)
    {
        std::string k = WKEY[i];
        double a = RANGE[i] / 2, x = wheels[i]->x * a, y = wheels[i]->y * a;
        double q = std::sqrt(3.0) / 2;
        write(k + "_r", y);
        write(k + "_g", -q * x - y / 2);
        write(k + "_b", q * x - y / 2);
    }
    void showCurve()
    {
        const QColor colors[4] = {Qt::white, QColor(255, 80, 80), QColor(80, 220, 100),
                                  QColor(90, 140, 255)};
        curve->color = colors[channel->currentIndex()];
        curve->pts = stored[channel->currentIndex()];
        curve->update();
    }
    void writeCurve()
    {
        stored[channel->currentIndex()] = curve->pts;
        obs_source_t *src = current();
        if (!src)
            return;
        QString text;
        for (const QPointF &p : curve->pts)
            text += QString("%1,%2;").arg(p.x()).arg(p.y());
        obs_data_t *d = obs_data_create();
        obs_data_set_string(d, CKEY[channel->currentIndex()], text.toUtf8().constData());
        obs_source_update(src, d);
        obs_data_release(d);
        obs_source_release(src);
    }
    void resetSliders(int first, int last)
    {
        for (int i = first; i < last; i++)
            sliders[i]->setValue(qRound(GLOBALS[i].def * 1000));
    }
    void load()
    {
        obs_source_t *src = current();
        if (!src)
            return;
        obs_data_t *s = obs_source_get_settings(src);
        loading = true;
        for (int i = 0; i < 4; i++) {
            std::string k = WKEY[i];
            double a = RANGE[i] / 2;
            double r = obs_data_get_double(s, (k + "_r").c_str());
            double g = obs_data_get_double(s, (k + "_g").c_str());
            double b = obs_data_get_double(s, (k + "_b").c_str());
            wheels[i]->x = (b - g) / std::sqrt(3.0) / a;
            wheels[i]->y = r / a;
            wheels[i]->update();
            masters[i]->setValue(qRound(obs_data_get_double(s, (k + "_m").c_str()) * 1000));
        }
        for (int i = 0; i < 16; i++)
            sliders[i]->setValue(qRound(obs_data_get_double(s, GLOBALS[i].key) * 1000));
        loading = false;
        for (int i = 0; i < 4; i++)
            stored[i] = parsePoints(obs_data_get_string(s, CKEY[i]));
        showCurve();
        obs_data_release(s);
        obs_source_release(src);
    }

public:
    void refresh()
    {
        list->clear();
        auto find = [](void *param, obs_source_t *src) {
            obs_source_enum_filters(src, [](obs_source_t *parent, obs_source_t *child, void *box) {
                if (std::string(obs_source_get_unversioned_id(child)) == ID)
                    static_cast<QComboBox *>(box)->addItem(
                        QString::fromUtf8(obs_source_get_name(parent)),
                        QString::fromUtf8(obs_source_get_uuid(child)));
            }, param);
            return true;
        };
        obs_enum_sources(find, list); /* cámaras y demás fuentes */
        obs_enum_scenes(find, list);  /* escenas */
        load();
    }
    Panel()
    {
        auto *root = new QVBoxLayout(this);
        auto *top = new QHBoxLayout;
        auto *reload = new QPushButton("Actualizar lista");
        top->addWidget(list, 1);
        top->addWidget(reload);
        root->addLayout(top);
        connect(reload, &QPushButton::clicked, this, [this] { refresh(); });
        connect(list, &QComboBox::activated, this, [this] { load(); });

        auto *grid = new QGridLayout;
        const char *titles[4] = {"Lift (sombras)", "Gamma (medios)", "Gain (luces)", "Offset (todo)"};
        for (int i = 0; i < 4; i++) {
            wheels[i] = new Wheel;
            masters[i] = new QSlider(Qt::Horizontal);
            int lim = int(RANGE[i] * 1000);
            masters[i]->setRange(-lim, lim);
            wheels[i]->changed = [this, i] { writeWheel(i); };
            connect(masters[i], &QSlider::valueChanged, this,
                    [this, i](int v) { write(std::string(WKEY[i]) + "_m", v / 1000.0); });
            grid->addWidget(new QLabel(titles[i]), 0, i, Qt::AlignCenter);
            grid->addWidget(wheels[i], 1, i, Qt::AlignCenter);
            grid->addWidget(masters[i], 2, i);
            auto *resetWheel = new QPushButton("Restablecer");
            grid->addWidget(resetWheel, 3, i);
            connect(resetWheel, &QPushButton::clicked, this, [this, i] {
                wheels[i]->x = wheels[i]->y = 0;
                wheels[i]->update();
                writeWheel(i);
                masters[i]->setValue(0);
            });
        }
        root->addLayout(grid);

        auto *form = new QFormLayout;
        auto *box = new QGroupBox("Efectos");
        auto *effects = new QFormLayout(box);
        for (int i = 0; i < 16; i++) {
            sliders[i] = new QSlider(Qt::Horizontal);
            sliders[i]->setRange(int(GLOBALS[i].min * 1000), int(GLOBALS[i].max * 1000));
            sliders[i]->setValue(int(GLOBALS[i].def * 1000));
            connect(sliders[i], &QSlider::valueChanged, this,
                    [this, i](int v) { write(GLOBALS[i].key, v / 1000.0); });
            (i < 7 ? form : effects)->addRow(QString::fromUtf8(GLOBALS[i].title), sliders[i]);
        }
        root->addLayout(form);

        channel->addItems({"Curva maestra (RGB)", "Curva roja", "Curva verde", "Curva azul"});
        auto *reset = new QPushButton("Restablecer esta curva");
        root->addWidget(channel);
        root->addWidget(curve, 0, Qt::AlignCenter);
        root->addWidget(reset);
        curve->changed = [this] { writeCurve(); };
        connect(channel, &QComboBox::currentIndexChanged, this, [this] { showCurve(); });
        connect(reset, &QPushButton::clicked, this, [this] {
            curve->pts = parsePoints("");
            curve->update();
            writeCurve();
        });
        auto *resetBasic = new QPushButton("Restablecer ajustes");
        form->addRow(resetBasic);
        connect(resetBasic, &QPushButton::clicked, this, [this] { resetSliders(0, 7); });
        auto *resetEffects = new QPushButton("Restablecer efectos");
        effects->addRow(resetEffects);
        connect(resetEffects, &QPushButton::clicked, this, [this] { resetSliders(7, 16); });
        root->addWidget(box);
        root->addStretch();
    }
};

bool obs_module_load(void)
{
    static obs_source_info info = {};
    info.id = ID;
    info.type = OBS_SOURCE_TYPE_FILTER;
    info.output_flags = OBS_SOURCE_VIDEO;
    info.get_name = [](void *) { return "Color Pro (ruedas)"; };
    info.create = create;
    info.destroy = destroy;
    info.update = update;
    info.video_render = render;
    info.get_defaults = defaults;
    obs_register_source(&info);

    Panel *panel = new Panel;
    QScrollArea *scroll = new QScrollArea;
    scroll->setWidgetResizable(true);
    scroll->setWidget(panel);
    obs_frontend_add_dock_by_id("ruedas_color_dock", "Ruedas de color", scroll);
    obs_frontend_add_event_callback(
        [](obs_frontend_event event, void *p) {
            if (event == OBS_FRONTEND_EVENT_FINISHED_LOADING ||
                event == OBS_FRONTEND_EVENT_SCENE_COLLECTION_CHANGED)
                static_cast<Panel *>(p)->refresh();
        },
        panel);
    return true;
}
