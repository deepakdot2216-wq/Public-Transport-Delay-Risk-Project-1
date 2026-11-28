def render_gauge_html(probability_pct):
    bar_color = "#fb7185" if probability_pct >= 50 else "#34d399"
    st.html(f"""
    <div style="padding: 12px 6px;">
        <div style="display:flex; justify-content:space-between; margin-bottom:8px;">
            <span style="color:#94a3b8; font-size:13px; font-weight:700;">HIGH DELAY PROBABILITY</span>
            <span style="color:{bar_color}; font-family:'JetBrains Mono',monospace; font-size:22px; font-weight:700;">
                {probability_pct:.1f}%
            </span>
        </div>
        <div style="width:100%; height:14px; background:rgba(15,23,42,0.8); border-radius:999px; overflow:hidden; border:1px solid rgba(148,163,184,0.25);">
            <div style="width:{min(max(probability_pct, 0), 100):.1f}%; height:100%; background:{bar_color}; border-radius:999px;"></div>
        </div>
        <div style="display:flex; justify-content:space-between; color:#64748b; font-size:11px; margin-top:6px;">
            <span>0% (Low)</span>
            <span>50% Threshold</span>
            <span>100% (Critical)</span>
        </div>
    </div>
    """)


def render_borough_comparison_html(run_type_val, breakdown_val, school_age_val, students_val, selected_boro):
    boroughs = ["Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island"]
    classes = list(model.classes_) if hasattr(model, "classes_") else []
    rows_html = ""

    for b in boroughs:
        row = prepare_features(run_type_val, b, breakdown_val, school_age_val, students_val)
        p = float(model.predict_proba(row)[0][classes.index(1)]) * 100 if 1 in classes else 0.0
        highlight = "#22d3ee" if b == selected_boro else "#475569"
        label_color = "#67e8f9" if b == selected_boro else "#cbd5e1"
        rows_html += f"""
        <div style="margin-bottom:10px;">
            <div style="display:flex; justify-content:space-between; font-size:13px; margin-bottom:4px;">
                <span style="color:{label_color}; font-weight:{'700' if b == selected_boro else '500'};">{b}</span>
                <span style="color:#e2e8f0; font-family:'JetBrains Mono',monospace;">{p:.1f}%</span>
            </div>
            <div style="width:100%; height:10px; background:rgba(15,23,42,0.8); border-radius:999px; overflow:hidden;">
                <div style="width:{min(max(p, 0), 100):.1f}%; height:100%; background:{highlight}; border-radius:999px;"></div>
            </div>
        </div>
        """

    st.html(f"""
    <div style="padding: 8px 4px;">
        <div style="color:#cbd5e1; font-size:14px; font-weight:700; margin-bottom:14px;">
            Cross-Borough Delay Risk Comparison (Same Incident Profile)
        </div>
        {rows_html}
    </div>
    """)
